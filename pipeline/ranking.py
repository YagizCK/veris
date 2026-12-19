"""
Adım 3: Çift Dilli (TR+EN) Kullanıcı Profil Vektörü + EMA Etkileşim Güncellemesi +
Kaynak Çeşitliliği Cezalı ve Odak/Keşif Sürgülü MMR Sıralaması.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer

from pipeline.config import (
    EMA_ALPHA,
    FOCUS_RATIO,
    FOCUS_RATIO_MAX,
    FOCUS_RATIO_MIN,
    INTERACTION_WEIGHTS,
    MIN_RELEVANCE_SCORE,
    ROUNDUP_PENALTY,
    SOURCE_REPEAT_PENALTY,
    TOP_K_CARDS,
)
from pipeline.schemas import EventCluster
from pipeline.utils import encode_texts, is_roundup_item


def apply_interaction_ema(
    profile_vec: np.ndarray,
    cluster_vec: np.ndarray,
    action: str,
    ema_alpha: float = EMA_ALPHA,
) -> np.ndarray:
    """
    Tek bir etkileşimle kullanıcı profil vektörünü EMA ile günceller.
    swipe_skip = 0.0 (nötr), show_less = -0.8, save = +1.0, vb.
    """
    w = INTERACTION_WEIGHTS.get(action, 0.0)
    if w == 0.0:
        return profile_vec
    updated = profile_vec + (ema_alpha * w) * cluster_vec
    norm = float(np.linalg.norm(updated))
    return (updated / norm) if norm > 0 else updated


def build_user_profile_vector(
    embedder: SentenceTransformer,
    user_profiles: Sequence[str],
    interactions: Optional[List[Dict[str, Any]]] = None,
    ema_alpha: float = EMA_ALPHA,
) -> np.ndarray:
    """
    Çift dilli (TR + EN) profil vektörünü oluşturur; geçmiş etkileşimler varsa
    EMA (üstel hareketli ortalama) ile dinamik olarak günceller.
    """
    non_empty = [p.strip() for p in user_profiles if p and p.strip()]
    if not non_empty:
        raise ValueError("En az bir kullanıcı odak profili metni gereklidir.")

    prof_vecs = encode_texts(embedder, non_empty, is_query=True)
    vec = np.mean(prof_vecs, axis=0)
    norm = float(np.linalg.norm(vec))
    vec = (vec / norm) if norm > 0 else vec

    if interactions:
        for ev in interactions:
            action = ev.get("action", "")
            w = INTERACTION_WEIGHTS.get(action, 0.0)
            if w == 0.0:
                continue
            if ev.get("vector") is not None:
                ev_vec = np.asarray(ev["vector"], dtype=np.float32)
            elif ev.get("text"):
                ev_vec = encode_texts(embedder, [ev["text"]], is_query=False)[0]
            else:
                continue
            vec = apply_interaction_ema(vec, ev_vec, action, ema_alpha=ema_alpha)
    return vec


def clamp_focus_ratio(focus_ratio: float) -> float:
    return max(FOCUS_RATIO_MIN, min(FOCUS_RATIO_MAX, float(focus_ratio)))


def rank_clusters_mmr(
    clusters: Sequence[EventCluster],
    user_vec: np.ndarray,
    seen_cluster_ids: Optional[Set[int]] = None,
    top_k: int = TOP_K_CARDS,
    focus_ratio: float = FOCUS_RATIO,
) -> Tuple[List[EventCluster], Dict[str, Any]]:
    """
    Görülen kartları eler, MIN_RELEVANCE_SCORE kapısını uygular, min-max normalize
    alaka + güncellik + çoklu kaynak bonusu - roundup cezası - aynı kaynak tekrar cezası
    ile kullanıcıya özel MMR sıralaması yapar.
    """
    now_ts = time.time()
    effective_focus = clamp_focus_ratio(focus_ratio)
    seen_ids = seen_cluster_ids or set()
    active_clusters = [c for c in clusters if c.cluster_id not in seen_ids]

    if not active_clusters:
        return [], {
            "bilingual_profile_used": True,
            "focus_ratio": effective_focus,
            "min_relevance_gate": MIN_RELEVANCE_SCORE,
            "eligible_count": 0,
            "filtered_out_count": 0,
            "relevance_range": [0.0, 0.0],
            "selected_trace": [],
        }

    for cl in active_clusters:
        cl.relevance_score = float(np.dot(user_vec, cl.centroid))

    eligible = [c for c in active_clusters if c.relevance_score >= MIN_RELEVANCE_SCORE]
    filtered_out_count = len(active_clusters) - len(eligible)
    if len(eligible) < top_k:
        eligible = sorted(
            active_clusters, key=lambda c: c.relevance_score, reverse=True
        )[: max(top_k, len(eligible))]
        filtered_out_count = len(active_clusters) - len(eligible)

    rel_vals = [c.relevance_score for c in eligible]
    rel_min, rel_max = min(rel_vals), max(rel_vals)
    rel_span = max(1e-6, rel_max - rel_min)

    selected: List[EventCluster] = []
    remaining = list(eligible)
    selection_trace: List[Dict[str, Any]] = []
    # O(N*K) artımlı maksimum benzerlik ve kaynak sayacı (matematiksel olarak birebir aynı)
    max_sim_map: Dict[int, float] = {cl.cluster_id: 0.0 for cl in remaining}
    selected_source_counts: Dict[str, int] = {}

    while remaining and len(selected) < top_k:
        best_cl: Optional[EventCluster] = None
        best_mmr = -1e9
        best_breakdown: Dict[str, Any] = {}

        for cl in remaining:
            norm_rel = (cl.relevance_score - rel_min) / rel_span
            age_hours = max(0.0, (now_ts - cl.latest_ts) / 3600.0)
            recency = math.exp(-0.02 * age_hours)
            multi_source_bonus = min(0.10, 0.05 * max(0, len(cl.items) - 1))
            is_roundup = (
                all(is_roundup_item(it.title, it.url) for it in cl.items)
                if cl.items
                else False
            )
            roundup_pen = ROUNDUP_PENALTY if is_roundup else 0.0

            lead_src = cl.items[0].source_name if cl.items else "unknown"
            same_source_count = selected_source_counts.get(lead_src, 0)
            source_div_pen = SOURCE_REPEAT_PENALTY * same_source_count

            base_utility = (
                0.75 * norm_rel
                + 0.25 * recency
                + multi_source_bonus
                - roundup_pen
                - source_div_pen
            )
            max_sim_selected = max_sim_map[cl.cluster_id]
            mmr_score = (
                effective_focus * base_utility
                - (1.0 - effective_focus) * max_sim_selected
            )

            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_cl = cl
                best_breakdown = {
                    "cluster_id": cl.cluster_id,
                    "lead_source": lead_src,
                    "lead_title": cl.items[0].title if cl.items else "",
                    "source_count": len(cl.items),
                    "raw_relevance": round(cl.relevance_score, 4),
                    "norm_relevance": round(norm_rel, 4),
                    "age_hours": round(age_hours, 2),
                    "recency": round(recency, 4),
                    "multi_source_bonus": round(multi_source_bonus, 4),
                    "roundup_penalty": round(roundup_pen, 4),
                    "source_diversity_penalty": round(source_div_pen, 4),
                    "max_sim_to_selected": round(max_sim_selected, 4),
                    "mmr_score": round(mmr_score, 4),
                }

        assert best_cl is not None
        best_cl.final_rank_score = best_mmr
        best_cl.rank_debug = best_breakdown
        selected.append(best_cl)
        selection_trace.append(best_breakdown)
        remaining.remove(best_cl)

        best_lead_src = best_cl.items[0].source_name if best_cl.items else "unknown"
        selected_source_counts[best_lead_src] = (
            selected_source_counts.get(best_lead_src, 0) + 1
        )
        for cl in remaining:
            sim = float(np.dot(cl.centroid, best_cl.centroid))
            if sim > max_sim_map[cl.cluster_id]:
                max_sim_map[cl.cluster_id] = sim

    return selected, {
        "bilingual_profile_used": True,
        "focus_ratio": effective_focus,
        "min_relevance_gate": MIN_RELEVANCE_SCORE,
        "eligible_count": len(eligible),
        "filtered_out_count": filtered_out_count,
        "relevance_range": [round(rel_min, 4), round(rel_max, 4)],
        "selected_trace": selection_trace,
    }
