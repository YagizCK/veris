"""
Veritabanı destekli artımlı boru hattı çalıştırıcısı:
1. Aktif kaynaklardan RSS + HN Algolia toplama (`pipeline.ingestion`)
2. BGE-M3 embedding + pgvector üzerinden YALNIZCA son 72 saatteki aktif kümelerle
   (top-10 aday) Complete-Linkage + Varlık Kapısı + Zaman Bozunumu artımlı eşleştirme
3. Ortak katman sentezi (headline + maks 4 atomik claim) + mDeBERTa NLI doğrulama
   + 1 tekrar haklı otomatik düzeltme
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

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
    INCREMENTAL_TOP_K_CANDIDATES,
)
from pipeline.ingestion import enrich_items_texts, fetch_items_from_sources
from pipeline.llm import _extract_retry_after_seconds, _is_non_retryable_quota_error
from pipeline.models_cache import get_embedder, get_verifier
from pipeline.schemas import EventCluster, NewsItem, SourceSpec
from pipeline.synthesis import repair_failed_synthesis, synthesize_facts
from pipeline.utils import create_llm_client

logger = logging.getLogger("veris.pipeline_runner")


def _is_connection_error(exc: Exception) -> bool:
    """Yerel veya uzak LLM sunucusuna bağlantı kurulamadığında True döner."""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = type(cur).__name__.lower()
        msg = str(cur).lower()
        if (
            "connectionerror" in name
            or "connecterror" in name
            or "connection refused" in msg
            or "failed to establish a new connection" in msg
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False

ProgressCallback = Callable[[dict[str, Any]], Awaitable[None]] | None
_verifier_infer_lock = threading.Lock()
_source_health: dict[str, dict[str, Any]] = {}


def get_source_health() -> dict[str, dict[str, Any]]:
    return dict(_source_health)


async def _save_source_health(feed_stats: list[dict[str, Any]]) -> None:
    if not feed_stats:
        return
    checked_at = datetime.now(UTC).isoformat()
    _source_health.clear()
    for entry in feed_stats:
        key = str(entry.get("feed_url") or entry.get("source_name") or "")
        _source_health[key] = {
            "source_name": entry.get("source_name"),
            "http_status": entry.get("http_status"),
            "elapsed_sec": entry.get("elapsed_sec"),
            "kept": entry.get("kept", 0),
            "skipped": entry.get("skipped", 0),
            "error": entry.get("error"),
            "checked_at": checked_at,
        }


@dataclass
class _ClusterWorkItem:
    cluster_id: int
    news_items: list[NewsItem]
    raw_titles: list[str]
    entities: list[str]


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


async def _fetch_active_cluster_candidates(
    session: AsyncSession,
    item_embedding: list[float],
    cutoff_dt: datetime,
    limit: int = INCREMENTAL_TOP_K_CANDIDATES,
) -> list[EventClusterModel]:
    """pgvector HNSW cosine mesafesiyle son 72 saatteki en yakın top-10 kümeyi getirir."""
    stmt = (
        select(EventClusterModel)
        .where(
            EventClusterModel.latest_at >= cutoff_dt,
            EventClusterModel.centroid.is_not(None),
        )
        .options(
            selectinload(EventClusterModel.raw_items).selectinload(RawItemModel.source)
        )
        .order_by(EventClusterModel.centroid.cosine_distance(item_embedding))
        .limit(limit)
    )
    return list((await session.execute(stmt)).scalars().all())


def _synthesize_and_verify_cluster(
    usable_sources: list[NewsItem],
    enable_verification: bool = True,
) -> tuple[Any, dict[str, Any], dict[str, Any] | None, bool]:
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
    with _verifier_infer_lock:
        source_index = verifier.build_source_index(usable_sources)
        initial_verification = verifier.verify_facts(
            facts, usable_sources, source_index=source_index
        )

    repair_debug: dict[str, Any] | None = None
    final_verification = initial_verification
    needs_repair = not initial_verification["headline_check"]["supported"] or any(
        not c["supported"] for c in initial_verification["claims"]
    )
    if needs_repair:
        logger.info("Doğrulama eşiği aşılamadı; 1 tekrar düzeltme çalıştırılıyor...")
        facts, repair_debug = repair_failed_synthesis(
            llm_client, usable_sources, facts, initial_verification
        )
        with _verifier_infer_lock:
            final_verification = verifier.verify_facts(
                facts,
                usable_sources,
                source_index=source_index,
                previous_verification=initial_verification,
            )

    meta = {
        "llm_model": facts_debug.get("model"),
        "verification_enabled": True,
        "thinking_disabled_applied": facts_debug.get("thinking_disabled_applied"),
        "facts_elapsed_sec": facts_debug.get("elapsed_sec"),
        "verification_elapsed_sec": final_verification.get("elapsed_sec"),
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
    max_synthesize: int | None = None,
    progress_cb: ProgressCallback = None,
) -> dict[str, Any]:
    """
    Uçtan uca artımlı VERIS boru hattını çalıştırır ve veritabanını günceller.
    """
    settings = get_settings()
    synth_limit = max_synthesize or settings.pipeline_max_synthesize_per_run
    t_start = time.time()

    async def notify(
        stage: str, detail: str, extra: dict[str, Any] | None = None
    ) -> None:
        if progress_cb is not None:
            payload = {"stage": stage, "message": detail}
            if extra:
                payload.update(extra)
            await progress_cb(payload)

    async with AsyncSessionLocal() as session:
        await ensure_default_seed(session, compute_embedding=False)

        await notify("ingestion", "Yeni haberler taranıyor...")
        active_sources_rows = (
            (
                await session.execute(
                    select(SourceModel)
                    .where(SourceModel.is_active.is_(True))
                    .order_by(SourceModel.id.asc())
                )
            )
            .scalars()
            .all()
        )

        source_specs = [
            SourceSpec(source_id=s.id, name=s.name, type=s.type, url=s.url)
            for s in active_sources_rows
        ]

        existing_urls = set(
            (await session.execute(select(RawItemModel.canonical_url))).scalars().all()
        )

        new_items, ingestion_stats = await asyncio.to_thread(
            fetch_items_from_sources,
            source_specs,
            existing_urls,
            prefetch_empty_summaries=False,
        )
        await _save_source_health(ingestion_stats.get("feed_stats") or [])

        # 2) Embedding + son 72 saat pgvector top-10 artımlı kümeleme
        merged_count = 0
        new_clusters_count = 0

        if new_items and not settings.enable_clustering:
            # Kümeleme kapalı: BGE-M3 hiç yüklenmez, HNSW indeksine sıfır vektör yazılmaz
            await notify("clustering", "Haberler düzenleniyor...")
            for it in sorted(new_items, key=lambda x: x.published_ts, reverse=True):
                pub_dt = datetime.fromtimestamp(it.published_ts, tz=UTC)
                db_cluster = EventClusterModel(
                    centroid=None,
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

            await session.commit()
        elif new_items:
            await notify(
                "clustering",
                "Haberler düzenleniyor...",
            )
            embedder = await asyncio.to_thread(get_embedder)
            await asyncio.to_thread(embed_items, new_items, embedder)

            cutoff_dt = datetime.now(UTC) - timedelta(hours=ACTIVE_CLUSTER_WINDOW_HOURS)

            for it in sorted(new_items, key=lambda x: x.published_ts, reverse=True):
                assert it.embedding is not None
                emb_list = [float(x) for x in it.embedding.tolist()]
                pub_dt = datetime.fromtimestamp(it.published_ts, tz=UTC)

                candidate_rows = await _fetch_active_cluster_candidates(
                    session, emb_list, cutoff_dt, limit=INCREMENTAL_TOP_K_CANDIDATES
                )

                candidate_clusters: list[EventCluster] = []
                row_by_id: dict[int, EventClusterModel] = {}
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
                    db_cluster.latest_at = max(db_cluster.latest_at, pub_dt)

                    merged_count += 1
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

            await session.commit()

        # 3) Sentezlenmemiş kümeleri kullanıcı alaka sırasına göre seç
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

        # Sabit AI profili yanlılığı YOK: tüm güncel kümeler güncellik + çoklu kaynak
        # puanıyla sıralanıp kaynak başına round-robin seçilir (tüm kategoriler eşit işlenir).
        now_ts = time.time()

        def neutral_priority_key(cl: EventClusterModel) -> float:
            age_h = max(0.0, (now_ts - cl.latest_at.timestamp()) / 3600.0)
            rec = float(np.exp(-0.02 * age_h))
            multi_bonus = min(0.30, 0.12 * max(0, len(cl.raw_items) - 1))
            return rec + multi_bonus

        buckets: dict[int, list[EventClusterModel]] = {}
        for cl in sorted(pending_clusters, key=neutral_priority_key, reverse=True):
            lead_source_id = cl.raw_items[0].source_id if cl.raw_items else -1
            buckets.setdefault(lead_source_id, []).append(cl)

        candidates_for_synth: list[EventClusterModel] = []
        round_idx = 0
        while len(candidates_for_synth) < synth_limit:
            added_this_round = False
            for bucket in buckets.values():
                if round_idx < len(bucket):
                    candidates_for_synth.append(bucket[round_idx])
                    added_this_round = True
                    if len(candidates_for_synth) >= synth_limit:
                        break
            if not added_this_round:
                break
            round_idx += 1

        # ORM nesnelerini izole plain-Python çalışma öğelerine ayır (rollback sonrası MissingGreenlet imkansız)
        work_items: list[_ClusterWorkItem] = [
            _ClusterWorkItem(
                cluster_id=cl_row.id,
                news_items=[
                    _orm_item_to_news_item(
                        ri, ri.source.name if ri.source else "Source"
                    )
                    for ri in cl_row.raw_items
                ],
                raw_titles=[ri.title for ri in cl_row.raw_items],
                entities=list(cl_row.entities or []),
            )
            for cl_row in candidates_for_synth
        ]

    # Sentez & doğrulama: her küme kendi izole DB oturumunda, I/O + LLM paralel işlenir
    synthesized_ids: list[int] = []
    failed_clusters: list[dict[str, Any]] = []
    quota_exhausted = False
    quota_retry_after_sec: float | None = None
    llm_unreachable = False
    total_work = len(work_items)
    completed_work = 0
    progress_lock = asyncio.Lock()

    try:
        concurrency = max(1, min(8, int(os.getenv("PIPELINE_CONCURRENCY", "4"))))
    except ValueError:
        concurrency = 4
    sem = asyncio.Semaphore(concurrency)

    async def _process_one_cluster(work: _ClusterWorkItem) -> None:
        nonlocal completed_work, quota_exhausted, quota_retry_after_sec, llm_unreachable
        async with sem:
            if quota_exhausted or llm_unreachable:
                return
            t_card = time.time()
            try:
                usable_sources, _ = await asyncio.to_thread(
                    enrich_items_texts, work.news_items, 4
                )

                # Zenginleştirilen tam metinleri raw_items tablosuna kaydet (izole oturum)
                async with AsyncSessionLocal() as item_session:
                    if work.news_items:
                        raw_ids = [ni.item_id for ni in work.news_items]
                        db_items = (
                            (
                                await item_session.execute(
                                    select(RawItemModel).where(
                                        RawItemModel.id.in_(raw_ids)
                                    )
                                )
                            )
                            .scalars()
                            .all()
                        )
                        db_by_id = {ri.id: ri for ri in db_items}
                        for ni in work.news_items:
                            db_ri = db_by_id.get(ni.item_id)
                            if db_ri is not None:
                                db_ri.full_text = ni.full_text
                                db_ri.fetch_status = ni.fetch_status

                    if not usable_sources:
                        await item_session.execute(
                            update(EventClusterModel)
                            .where(EventClusterModel.id == work.cluster_id)
                            .values(
                                verification_meta={
                                    "status": "skipped_no_usable_sources"
                                }
                            )
                        )
                        await item_session.commit()
                        return

                    await item_session.commit()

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

                async with AsyncSessionLocal() as save_session:
                    cl_row = (
                        await save_session.execute(
                            select(EventClusterModel).where(
                                EventClusterModel.id == work.cluster_id
                            )
                        )
                    ).scalar_one_or_none()
                    if cl_row is None:
                        return

                    cl_row.headline = facts.headline
                    cl_row.headline_verified = bool(
                        final_verification["headline_check"]["supported"]
                    )
                    cl_row.trust_score = float(final_verification["trust_score"])
                    cl_row.trust_badge = str(final_verification["badge"])
                    cl_row.support_ratio = str(final_verification["support_ratio"])
                    cl_row.repair_applied = repair_applied
                    cl_row.verification_meta = verif_meta
                    cl_row.synthesized_at = datetime.now(UTC)

                    await save_session.execute(
                        delete(ClusterClaimModel).where(
                            ClusterClaimModel.cluster_id == work.cluster_id
                        )
                    )
                    for pos, c_rep in enumerate(final_verification["claims"]):
                        save_session.add(
                            ClusterClaimModel(
                                cluster_id=work.cluster_id,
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

                    await save_session.commit()

                card_elapsed = round(time.time() - t_card, 2)
                logger.info(
                    "Küme #%s hazır: %.2fs (llm=%ss, verif=%ss, repair=%s, skor=%.2f)",
                    work.cluster_id,
                    card_elapsed,
                    verif_meta.get("facts_elapsed_sec") if verif_meta else "-",
                    verif_meta.get("verification_elapsed_sec") if verif_meta else "-",
                    repair_applied,
                    float(final_verification["trust_score"]),
                )
                async with progress_lock:
                    synthesized_ids.append(work.cluster_id)
            except Exception as e:
                if _is_non_retryable_quota_error(e):
                    first_hit = False
                    async with progress_lock:
                        if not quota_exhausted:
                            quota_exhausted = True
                            quota_retry_after_sec = _extract_retry_after_seconds(e)
                            first_hit = True
                    if first_hit:
                        wait_info = (
                            f" (~{quota_retry_after_sec / 3600:.1f} sa sonra)"
                            if quota_retry_after_sec and quota_retry_after_sec >= 3600
                            else (
                                f" (~{int(quota_retry_after_sec)} sn sonra)"
                                if quota_retry_after_sec
                                else ""
                            )
                        )
                        logger.warning(
                            "LLM ücretsiz/günlük kotası doldu; kalan kümeler duraklatıldı ve kota yenilenince tekrar denenecek%s.",
                            wait_info,
                        )
                elif _is_connection_error(e):
                    first_hit = False
                    async with progress_lock:
                        if not llm_unreachable:
                            llm_unreachable = True
                            first_hit = True
                    if first_hit:
                        logger.warning(
                            "LLM sunucusuna bağlanılamadı (%s / %s); kalan kümeler duraklatıldı. "
                            "Yerel LLM sunucusunun çalıştığından veya LLM_PROVIDER ayarının doğru olduğundan emin ol.",
                            settings.llm_provider,
                            settings.llm_base_url,
                        )
                else:
                    logger.exception("Küme #%s sentezlenemedi", work.cluster_id)
                    async with progress_lock:
                        failed_clusters.append(
                            {"cluster_id": work.cluster_id, "error": str(e)}
                        )
            finally:
                if quota_exhausted or llm_unreachable:
                    return
                async with progress_lock:
                    completed_work += 1
                    done_now = completed_work
                await notify(
                    "synthesis",
                    f"Haberler hazırlanıyor ({done_now}/{total_work})...",
                )

    if work_items:
        await notify("synthesis", f"Haberler hazırlanıyor (0/{total_work})...")
        await asyncio.gather(*(_process_one_cluster(w) for w in work_items))

    async with AsyncSessionLocal() as count_session:
        total_synthesized_in_db = (
            await count_session.execute(
                select(func.count(EventClusterModel.id)).where(
                    EventClusterModel.headline.is_not(None)
                )
            )
        ).scalar_one()

    pending_clusters_remaining = (
        max(0, len(pending_clusters) - len(synthesized_ids))
        if (quota_exhausted or llm_unreachable)
        else max(0, len(pending_clusters) - len(work_items))
    )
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
        "pending_clusters_remaining": pending_clusters_remaining,
        "quota_exhausted": quota_exhausted,
        "quota_retry_after_sec": quota_retry_after_sec,
        "llm_unreachable": llm_unreachable,
        "failed_clusters": failed_clusters,
        "total_synthesized_in_db": int(total_synthesized_in_db),
        "elapsed_sec": round(time.time() - t_start, 2),
    }
    await notify("completed", "Akış güncellendi.", {"result": result})
    return result
