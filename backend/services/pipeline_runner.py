"""
Veritabanı destekli artımlı boru hattı çalıştırıcısı:
1. Aktif kaynaklardan RSS + HN Algolia toplama (`pipeline.ingestion`)
2. BGE-M3 embedding + pgvector üzerinden YALNIZCA son 72 saatteki aktif kümelerle
   (top-10 aday) Complete-Linkage + Varlık Kapısı + Zaman Bozunumu artımlı eşleştirme
3. Ortak katman sentezi (headline + maks 4 atomik claim) + mDeBERTa NLI doğrulama
   + 1 tekrar haklı otomatik düzeltme + `fts_vector` (tsvector) güncellemesi
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.config import get_settings
from backend.database import AsyncSessionLocal
from backend.models import (
    ClusterClaimModel,
    EventClusterModel,
    RawItemModel,
    SourceModel,
)
from backend.seed import ensure_default_seed
from pipeline.clustering import (
    embed_items,
    match_item_to_active_clusters,
    recompute_centroid,
)
from pipeline.config import (
    ACTIVE_CLUSTER_WINDOW_HOURS,
    EMBEDDING_DIM,
    INCREMENTAL_TOP_K_CANDIDATES,
)
from pipeline.ingestion import enrich_items_texts, fetch_items_from_sources
from pipeline.models_cache import get_embedder, get_verifier
from pipeline.schemas import EventCluster, NewsItem, SourceSpec
from pipeline.synthesis import repair_failed_synthesis, synthesize_facts
from pipeline.utils import create_llm_client

logger = logging.getLogger("veris.pipeline_runner")

ProgressCallback = Optional[Callable[[Dict[str, Any]], Awaitable[None]]]


def _to_np(vec: Any) -> np.ndarray:
    return np.asarray(vec, dtype=np.float32)


def _orm_item_to_news_item(item: RawItemModel, source_name: str) -> NewsItem:
    return NewsItem(
        item_id=item.id,
        source_id=item.source_id,
        source_name=source_name,
        title=item.title,
        url=item.url,
        canonical_url=item.canonical_url,
        summary_raw=item.summary_raw or "",
        published_ts=item.published_at.timestamp(),
        full_text=item.full_text or "",
        fetch_status=item.fetch_status or "not_fetched",
        entities=set(item.entities or []),
        embedding=_to_np(item.embedding) if item.embedding is not None else None,
    )


async def _update_cluster_fts(
    session: AsyncSession, cluster_id: int, fts_text: str
) -> None:
    """PostgreSQL yerleşik tsvector (turkish + simple) alanını günceller."""
    combined_vector = func.to_tsvector("turkish", fts_text).op("||")(
        func.to_tsvector("simple", fts_text)
    )
    await session.execute(
        update(EventClusterModel)
        .where(EventClusterModel.id == cluster_id)
        .values(fts_vector=combined_vector)
    )


async def _fetch_active_cluster_candidates(
    session: AsyncSession,
    item_embedding: List[float],
    cutoff_dt: datetime,
    limit: int = INCREMENTAL_TOP_K_CANDIDATES,
) -> List[EventClusterModel]:
    """pgvector HNSW cosine mesafesiyle son 72 saatteki en yakın top-10 kümeyi getirir."""
    stmt = (
        select(EventClusterModel)
        .where(EventClusterModel.latest_at >= cutoff_dt)
        .options(
            selectinload(EventClusterModel.raw_items).selectinload(RawItemModel.source)
        )
        .order_by(EventClusterModel.centroid.cosine_distance(item_embedding))
        .limit(limit)
    )
    return list((await session.execute(stmt)).scalars().all())


def _synthesize_and_verify_cluster(
    usable_sources: List[NewsItem],
    enable_verification: bool = True,
) -> Tuple[Any, Dict[str, Any], Optional[Dict[str, Any]], bool]:
    """
    Senkron LLM sentezi + (ENABLE_VERIFICATION=1 ise) mDeBERTa NLI doğrulama + 1 tekrar düzeltme.
    ENABLE_VERIFICATION=0 iken mDeBERTa ve BGE-M3 hiç yüklenmez.
    """
    llm_client = create_llm_client()
    facts, facts_debug = synthesize_facts(llm_client, usable_sources)

    if not enable_verification:
        claims_out = []
        for c in facts.claims:
            src_idx = c.source_idx if 0 <= c.source_idx < len(usable_sources) else 0
            src = usable_sources[src_idx]
            claims_out.append(
                {
                    "text": c.text,
                    "llm_source_idx": c.source_idx,
                    "matched_source": src.source_name,
                    "matched_source_url": src.url,
                    "best_evidence_text": "",
                    "entailment": 1.0,
                    "effective_contradiction": 0.0,
                    "supported": True,
                    "unverified_numbers": [],
                }
            )
        n_claims = max(1, len(claims_out))
        bypass_verification = {
            "trust_score": 1.0,
            "support_ratio": f"{len(claims_out)}/{n_claims}",
            "badge": "DOĞRULAMA KAPALI",
            "headline_check": {"supported": True},
            "score_breakdown": {"verification_enabled": False},
            "claims": claims_out,
        }
        meta = {
            "llm_model": facts_debug.get("model"),
            "verification_enabled": False,
            "facts_elapsed_sec": facts_debug.get("elapsed_sec"),
        }
        return facts, bypass_verification, meta, False

    verifier = get_verifier()
    initial_verification = verifier.verify_facts(facts, usable_sources)

    repair_debug: Optional[Dict[str, Any]] = None
    final_verification = initial_verification
    needs_repair = not initial_verification["headline_check"]["supported"] or any(
        not c["supported"] for c in initial_verification["claims"]
    )
    if needs_repair:
        logger.info("Doğrulama eşiği aşılamadı; 1 tekrar düzeltme çalıştırılıyor...")
        facts, repair_debug = repair_failed_synthesis(
            llm_client, usable_sources, facts, initial_verification
        )
        final_verification = verifier.verify_facts(facts, usable_sources)

    meta = {
        "llm_model": facts_debug.get("model"),
        "verification_enabled": True,
        "thinking_disabled_applied": facts_debug.get("thinking_disabled_applied"),
        "facts_elapsed_sec": facts_debug.get("elapsed_sec"),
        "repair_triggered_by": repair_debug.get("triggered_by_issues")
        if repair_debug
        else None,
        "headline_check": final_verification["headline_check"],
        "score_breakdown": final_verification["score_breakdown"],
        "initial_trust_score": initial_verification["trust_score"]
        if repair_debug
        else None,
    }
    return facts, final_verification, meta, (repair_debug is not None)


async def run_incremental_pipeline(
    max_synthesize: Optional[int] = None,
    progress_cb: ProgressCallback = None,
) -> Dict[str, Any]:
    """
    Uçtan uca artımlı VERIS boru hattını çalıştırır ve veritabanını günceller.
    """
    settings = get_settings()
    synth_limit = max_synthesize or settings.pipeline_max_synthesize_per_run
    t_start = time.time()

    async def notify(stage: str, detail: str, extra: Optional[Dict[str, Any]] = None) -> None:
        if progress_cb is not None:
            payload = {"stage": stage, "message": detail}
            if extra:
                payload.update(extra)
            await progress_cb(payload)

    async with AsyncSessionLocal() as session:
        user, _ = await ensure_default_seed(
            session, compute_embedding=settings.enable_clustering
        )

        await notify("ingestion", "Yeni haberler taranıyor...")
        active_sources_rows = (
            await session.execute(
                select(SourceModel)
                .where(SourceModel.is_active.is_(True))
                .order_by(SourceModel.id.asc())
            )
        ).scalars().all()

        source_specs = [
            SourceSpec(
                source_id=s.id, name=s.name, type=s.type, url=s.url
            )
            for s in active_sources_rows
        ]

        existing_urls = set(
            (await session.execute(select(RawItemModel.canonical_url))).scalars().all()
        )

        new_items, ingestion_stats = await asyncio.to_thread(
            fetch_items_from_sources,
            source_specs,
            existing_urls,
            prefetch_empty_summaries=settings.enable_clustering,
        )

        # 2) Embedding + son 72 saat pgvector top-10 artımlı kümeleme
        merged_count = 0
        new_clusters_count = 0
        touched_cluster_ids: Set[int] = set()

        if new_items and not settings.enable_clustering:
            # Kümeleme kapalı: BGE-M3 hiç yüklenmeden her haber doğrudan tekil kart kümesi olur
            await notify("clustering", "Haberler düzenleniyor...")
            zero_vec = [0.0] * EMBEDDING_DIM
            for it in sorted(new_items, key=lambda x: x.published_ts, reverse=True):
                pub_dt = datetime.fromtimestamp(it.published_ts, tz=timezone.utc)
                db_cluster = EventClusterModel(
                    centroid=zero_vec,
                    entities=sorted(it.entities),
                    latest_at=pub_dt,
                )
                session.add(db_cluster)
                await session.flush()

                raw_row = RawItemModel(
                    source_id=it.source_id or active_sources_rows[0].id,
                    cluster_id=db_cluster.id,
                    title=it.title,
                    url=it.url,
                    canonical_url=it.canonical_url,
                    summary_raw=it.summary_raw,
                    full_text=it.full_text,
                    fetch_status=it.fetch_status,
                    published_at=pub_dt,
                    entities=sorted(it.entities),
                    embedding=None,
                )
                session.add(raw_row)
                await session.flush()

                new_clusters_count += 1
                touched_cluster_ids.add(db_cluster.id)

            await session.commit()
        elif new_items:
            await notify(
                "clustering",
                "Haberler düzenleniyor...",
            )
            embedder = await asyncio.to_thread(get_embedder)
            await asyncio.to_thread(embed_items, new_items, embedder)

            cutoff_dt = datetime.now(timezone.utc) - timedelta(
                hours=ACTIVE_CLUSTER_WINDOW_HOURS
            )

            for it in sorted(new_items, key=lambda x: x.published_ts, reverse=True):
                assert it.embedding is not None
                emb_list = [float(x) for x in it.embedding.tolist()]
                pub_dt = datetime.fromtimestamp(it.published_ts, tz=timezone.utc)

                candidate_rows = await _fetch_active_cluster_candidates(
                    session, emb_list, cutoff_dt, limit=INCREMENTAL_TOP_K_CANDIDATES
                )

                candidate_clusters: List[EventCluster] = []
                row_by_id: Dict[int, EventClusterModel] = {}
                for row in candidate_rows:
                    row_by_id[row.id] = row
                    existing_items = [
                        _orm_item_to_news_item(
                            ri, ri.source.name if ri.source else "Source"
                        )
                        for ri in row.raw_items
                    ]
                    candidate_clusters.append(
                        EventCluster(
                            cluster_id=row.id,
                            items=existing_items,
                            centroid=_to_np(row.centroid),
                            entities=set(row.entities or []),
                            latest_ts=row.latest_at.timestamp(),
                        )
                    )

                matched_cl, _ = match_item_to_active_clusters(it, candidate_clusters)

                if matched_cl is not None:
                    db_cluster = row_by_id[matched_cl.cluster_id]
                    raw_row = RawItemModel(
                        source_id=it.source_id or active_sources_rows[0].id,
                        cluster_id=db_cluster.id,
                        title=it.title,
                        url=it.url,
                        canonical_url=it.canonical_url,
                        summary_raw=it.summary_raw,
                        full_text=it.full_text,
                        fetch_status=it.fetch_status,
                        published_at=pub_dt,
                        entities=sorted(it.entities),
                        embedding=emb_list,
                    )
                    session.add(raw_row)
                    await session.flush()

                    # Centroid + entities + latest_at güncelle
                    all_embs = [
                        _to_np(ri.embedding)
                        for ri in db_cluster.raw_items
                        if ri.embedding is not None
                    ]
                    all_embs.append(it.embedding)
                    new_centroid = recompute_centroid(all_embs)

                    db_cluster.centroid = [float(x) for x in new_centroid.tolist()]
                    db_cluster.entities = sorted(
                        set(db_cluster.entities or []) | it.entities
                    )
                    if pub_dt > db_cluster.latest_at:
                        db_cluster.latest_at = pub_dt

                    merged_count += 1
                    touched_cluster_ids.add(db_cluster.id)
                else:
                    db_cluster = EventClusterModel(
                        centroid=emb_list,
                        entities=sorted(it.entities),
                        latest_at=pub_dt,
                    )
                    session.add(db_cluster)
                    await session.flush()

                    raw_row = RawItemModel(
                        source_id=it.source_id or active_sources_rows[0].id,
                        cluster_id=db_cluster.id,
                        title=it.title,
                        url=it.url,
                        canonical_url=it.canonical_url,
                        summary_raw=it.summary_raw,
                        full_text=it.full_text,
                        fetch_status=it.fetch_status,
                        published_at=pub_dt,
                        entities=sorted(it.entities),
                        embedding=emb_list,
                    )
                    session.add(raw_row)
                    await session.flush()

                    new_clusters_count += 1
                    touched_cluster_ids.add(db_cluster.id)

            await session.commit()

        # 3) Sentezlenmemiş (veya yeni kaynak eklenmiş) kümeleri kullanıcı alaka sırasına göre seç
        await notify(
            "synthesis",
            "Haberler hazırlanıyor...",
        )

        # Öncelik: headline'ı null olan kümeler (skipped_no_usable_sources hariç) + yeni kaynakla zenginleşenler
        pending_stmt = (
            select(EventClusterModel)
            .where(EventClusterModel.headline.is_(None))
            .options(
                selectinload(EventClusterModel.raw_items).selectinload(
                    RawItemModel.source
                )
            )
            .order_by(EventClusterModel.latest_at.desc())
            .limit(max(200, synth_limit * 3))
        )
        pending_clusters = [
            c
            for c in (await session.execute(pending_stmt)).scalars().all()
            if not (
                isinstance(c.verification_meta, dict)
                and c.verification_meta.get("status") == "skipped_no_usable_sources"
            )
        ]

        # Yeni kaynak birleşen ama zaten sentezlenmiş kümeleri de güncelleme adayına ekle
        if touched_cluster_ids:
            merged_existing_stmt = (
                select(EventClusterModel)
                .where(
                    EventClusterModel.id.in_(touched_cluster_ids),
                    EventClusterModel.headline.is_not(None),
                )
                .options(
                    selectinload(EventClusterModel.raw_items).selectinload(
                        RawItemModel.source
                    )
                )
            )
            merged_existing = list(
                (await session.execute(merged_existing_stmt)).scalars().all()
            )
            seen_pending = {c.id for c in pending_clusters}
            for mc in merged_existing:
                if mc.id not in seen_pending:
                    pending_clusters.append(mc)

        # Kullanıcı profil vektörüne göre sırala ki en alakalı kartlar önce üretilsin
        user_vec = (
            _to_np(user.profile_embedding)
            if user.profile_embedding is not None
            else None
        )
        now_ts = time.time()

        def priority_key(cl: EventClusterModel) -> float:
            age_h = max(0.0, (now_ts - cl.latest_at.timestamp()) / 3600.0)
            rec = float(np.exp(-0.02 * age_h))
            if not settings.enable_clustering or user_vec is None:
                return rec
            rel = float(np.dot(user_vec, _to_np(cl.centroid)))
            multi_bonus = min(0.10, 0.05 * max(0, len(cl.raw_items) - 1))
            return 0.70 * rel + 0.20 * rec + multi_bonus

        candidates_for_synth = sorted(
            pending_clusters, key=priority_key, reverse=True
        )[:synth_limit]

        synthesized_ids: List[int] = []
        failed_clusters: List[Dict[str, Any]] = []

        for idx, cl_row in enumerate(candidates_for_synth, start=1):
            await notify(
                "synthesis",
                f"Haberler hazırlanıyor ({idx}/{len(candidates_for_synth)})...",
            )
            news_items = [
                _orm_item_to_news_item(
                    ri, ri.source.name if ri.source else "Source"
                )
                for ri in cl_row.raw_items
            ]
            usable_sources, _ = await asyncio.to_thread(
                enrich_items_texts, news_items, 4
            )

            # Zenginleştirilen tam metinleri raw_items tablosuna geri kaydet
            item_by_id = {ri.id: ri for ri in cl_row.raw_items}
            for ni in news_items:
                db_ri = item_by_id.get(ni.item_id)
                if db_ri is not None:
                    db_ri.full_text = ni.full_text
                    db_ri.fetch_status = ni.fetch_status

            if not usable_sources:
                cl_row.verification_meta = {"status": "skipped_no_usable_sources"}
                await session.commit()
                continue

            try:
                (
                    facts,
                    final_verification,
                    verif_meta,
                    repair_applied,
                ) = await asyncio.to_thread(
                    _synthesize_and_verify_cluster,
                    usable_sources,
                    settings.enable_verification,
                )

                cl_row.headline = facts.headline
                cl_row.headline_verified = bool(
                    final_verification["headline_check"]["supported"]
                )
                cl_row.trust_score = float(final_verification["trust_score"])
                cl_row.trust_badge = str(final_verification["badge"])
                cl_row.support_ratio = str(final_verification["support_ratio"])
                cl_row.repair_applied = repair_applied
                cl_row.verification_meta = verif_meta
                cl_row.synthesized_at = datetime.now(timezone.utc)

                # Eski iddiaları silip güncel doğrulanmış iddiaları yaz
                await session.execute(
                    delete(ClusterClaimModel).where(
                        ClusterClaimModel.cluster_id == cl_row.id
                    )
                )
                claim_texts_for_fts: List[str] = []
                for pos, c_rep in enumerate(final_verification["claims"]):
                    claim_texts_for_fts.append(c_rep["text"])
                    session.add(
                        ClusterClaimModel(
                            cluster_id=cl_row.id,
                            position=pos,
                            claim_text=c_rep["text"],
                            source_name=c_rep["matched_source"],
                            source_url=c_rep.get("matched_source_url", ""),
                            evidence_sentence=c_rep.get("best_evidence_text", ""),
                            entailment=float(c_rep["entailment"]),
                            effective_contradiction=float(
                                c_rep["effective_contradiction"]
                            ),
                            unverified_numbers=list(
                                c_rep.get("unverified_numbers") or []
                            ),
                            supported=bool(c_rep["supported"]),
                        )
                    )

                fts_parts = [
                    facts.headline,
                    " ".join(claim_texts_for_fts),
                    " ".join(ri.title for ri in cl_row.raw_items),
                    " ".join(cl_row.entities or []),
                ]
                await session.flush()
                await _update_cluster_fts(
                    session, cl_row.id, " ".join(p for p in fts_parts if p)
                )
                await session.commit()
                synthesized_ids.append(cl_row.id)
            except Exception as e:
                logger.exception("Küme #%s sentezlenemedi: %s", cl_row.id, e)
                await session.rollback()
                failed_clusters.append({"cluster_id": cl_row.id, "error": str(e)})

        total_synthesized_in_db = (
            await session.execute(
                select(func.count(EventClusterModel.id)).where(
                    EventClusterModel.headline.is_not(None)
                )
            )
        ).scalar_one()

    result = {
        "fetched_new_items": len(new_items),
        "skipped_items": ingestion_stats.get("total_skipped", 0),
        "prefetched_empty_summaries": ingestion_stats.get(
            "prefetched_empty_summaries", 0
        ),
        "new_clusters_created": new_clusters_count,
        "merged_into_existing_clusters": merged_count,
        "synthesized_cards_this_run": len(synthesized_ids),
        "synthesized_cluster_ids": synthesized_ids,
        "failed_clusters": failed_clusters,
        "total_synthesized_in_db": int(total_synthesized_in_db),
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    await notify("completed", "Akış güncellendi.", {"result": result})
    return result
