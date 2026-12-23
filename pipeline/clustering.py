"""
Adım 2: BGE-M3 + Complete-Linkage (min_cos >= 0.62) + Varlık Kapısı
(ortak özel isim veya cos >= 0.82) + Zaman Bozunumu ile Olay Kümeleme.

Hem toplu (batch) hem de üretim için pgvector top-10 (son 72 saat aktif kümeler)
üzerinden artımlı (incremental) küme eşleştirmesini aynı çekirdek fonksiyonla yürütür.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer

from pipeline.config import (
    ALPHA_SEMANTIC,
    CLUSTER_THRESHOLD,
    HIGH_COS_BYPASS_ENTITY,
    MIN_ITEM_COS_LINKAGE,
    TIME_DECAY_LAMBDA,
)
from pipeline.schemas import EventCluster, NewsItem
from pipeline.utils import encode_texts, jaccard_sim


def build_item_embedding_text(item: NewsItem) -> str:
    """Tüm kaynaklarda sabit uzunluk standardı: Başlık + ilk 250 karakter."""
    return f"{item.title}. {item.summary_raw[:250]}" if item.summary_raw else item.title


def embed_items(items: list[NewsItem], embedder: SentenceTransformer) -> None:
    if not items:
        return
    texts = [build_item_embedding_text(it) for it in items]
    embeddings = encode_texts(embedder, texts, is_query=False)
    for it, emb in zip(items, embeddings, strict=True):
        it.embedding = emb


def recompute_centroid(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    mean_vec = np.mean(list(embeddings), axis=0)
    norm = float(np.linalg.norm(mean_vec))
    return (mean_vec / norm) if norm > 0 else mean_vec


def evaluate_cluster_candidate(
    item_embedding: np.ndarray,
    item_entities: set[str],
    item_published_ts: float,
    cluster_centroid: np.ndarray,
    cluster_entities: set[str],
    cluster_latest_ts: float,
    cluster_item_embeddings: Sequence[np.ndarray],
) -> dict[str, Any] | None:
    """
    Tek bir aday küme için Complete-Linkage + Varlık Kapısı + Zaman Bozunumu
    puanını hesaplar. Kapılardan biri geçilemezse None döner.
    """
    if not cluster_item_embeddings:
        return None

    min_cos = min(
        float(np.dot(item_embedding, existing_emb))
        for existing_emb in cluster_item_embeddings
    )
    if min_cos < MIN_ITEM_COS_LINKAGE:
        return None

    cos_centroid = float(np.dot(item_embedding, cluster_centroid))
    shared_entities = sorted(item_entities & cluster_entities)

    if not shared_entities and cos_centroid < HIGH_COS_BYPASS_ENTITY:
        return None

    ent_sim = jaccard_sim(item_entities, cluster_entities)
    hours_diff = abs(item_published_ts - cluster_latest_ts) / 3600.0
    decay = math.exp(-TIME_DECAY_LAMBDA * hours_diff)

    hybrid_score = (
        ALPHA_SEMANTIC * cos_centroid + (1.0 - ALPHA_SEMANTIC) * ent_sim
    ) * decay

    return {
        "min_cos_linkage": round(min_cos, 4),
        "cos_centroid": round(cos_centroid, 4),
        "entity_jaccard": round(ent_sim, 4),
        "shared_entities": shared_entities,
        "hours_diff": round(hours_diff, 2),
        "time_decay": round(decay, 4),
        "hybrid_score": round(hybrid_score, 4),
        "_raw_hybrid_score": hybrid_score,
    }


def match_item_to_active_clusters(
    item: NewsItem,
    candidate_clusters: Sequence[EventCluster],
) -> tuple[EventCluster | None, dict[str, Any]]:
    """
    Artımlı kümeleme: Yeni gelen tek bir içeriği pgvector'dan çekilen
    (son 72 saatlik top-10) aktif küme adaylarıyla eşleştirir.
    CLUSTER_THRESHOLD (0.68) üzerinde en yüksek hibrit skoru veren kümeyi döner.
    """
    assert item.embedding is not None, (
        "NewsItem.embedding kümelemeden önce hesaplanmalıdır."
    )

    best_cluster: EventCluster | None = None
    best_score = -1.0
    best_metrics: dict[str, Any] = {}

    for cl in candidate_clusters:
        existing_embs = [x.embedding for x in cl.items if x.embedding is not None]
        if not existing_embs:
            existing_embs = [cl.centroid]

        metrics = evaluate_cluster_candidate(
            item_embedding=item.embedding,
            item_entities=item.entities,
            item_published_ts=item.published_ts,
            cluster_centroid=cl.centroid,
            cluster_entities=cl.entities,
            cluster_latest_ts=cl.latest_ts,
            cluster_item_embeddings=existing_embs,
        )
        if metrics is None:
            continue

        raw_score = metrics["_raw_hybrid_score"]
        if raw_score > best_score:
            best_score = raw_score
            best_cluster = cl
            best_metrics = {
                k: v for k, v in metrics.items() if k != "_raw_hybrid_score"
            }

    if best_cluster is not None and best_score >= CLUSTER_THRESHOLD:
        return best_cluster, best_metrics
    return None, {}


def cluster_items(
    items: list[NewsItem], embedder: SentenceTransformer
) -> tuple[list[EventCluster], dict[str, Any]]:
    """Toplu (in-memory) kümeleme; veris_pipeline.py ile birebir aynı sonucu üretir."""
    if not items:
        return [], {
            "input_items": 0,
            "total_clusters": 0,
            "multi_source_count": 0,
            "merge_logs": [],
        }

    embed_items(items, embedder)

    clusters: list[EventCluster] = []
    merge_logs: list[dict[str, Any]] = []

    for it in sorted(items, key=lambda x: x.published_ts, reverse=True):
        assert it.embedding is not None
        best_cluster, best_metrics = match_item_to_active_clusters(it, clusters)

        if best_cluster is not None:
            best_cluster.items.append(it)
            best_cluster.entities.update(it.entities)
            best_cluster.latest_ts = max(best_cluster.latest_ts, it.published_ts)
            best_cluster.centroid = recompute_centroid(
                [x.embedding for x in best_cluster.items if x.embedding is not None]
            )
            merge_logs.append(
                {
                    "merged_into_cluster_id": best_cluster.cluster_id,
                    "item_id": it.item_id,
                    "source": it.source_name,
                    "title": it.title,
                    "metrics": best_metrics,
                }
            )
        else:
            clusters.append(
                EventCluster(
                    cluster_id=len(clusters) + 1,
                    items=[it],
                    centroid=it.embedding.copy(),
                    entities=set(it.entities),
                    latest_ts=it.published_ts,
                )
            )

    multi_clusters = [c for c in clusters if len(c.items) > 1]
    return clusters, {
        "input_items": len(items),
        "total_clusters": len(clusters),
        "multi_source_count": len(multi_clusters),
        "merge_logs": merge_logs,
    }
