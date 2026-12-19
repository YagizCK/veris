"""
Akış sıralama (MMR), kişisel çıkarım & analitik derinleştirme önbellekleme ve
kaydedilen kartlarda hibrit arama (PostgreSQL tsvector FTS + pgvector kosinüs benzerliği).
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.config import get_settings
from backend.models import (
    EventClusterModel,
    RawItemModel,
    UserImplicationModel,
    UserInteractionModel,
    UserModel,
)
from backend.schemas import (
    ClaimOut,
    FeedCardOut,
    FeedResponse,
    SavedResponse,
    SourceItemOut,
)
from pipeline.ingestion import enrich_items_texts
from pipeline.models_cache import get_embedder
from pipeline.ranking import clamp_focus_ratio, rank_clusters_mmr
from pipeline.schemas import EventCluster, NewsItem
from pipeline.synthesis import synthesize_deep_dive
from pipeline.utils import create_llm_client, encode_texts


def _to_np(vec: Any) -> np.ndarray:
    return np.asarray(vec, dtype=np.float32)


def is_cluster_trust_eligible(cluster: EventClusterModel) -> bool:
    """Düşük güvenli (UYARI veya trust_score < min_feed_trust_score) kartları akıştan sessizce eler."""
    settings = get_settings()
    if not settings.enable_verification:
        return True
    badge_up = (cluster.trust_badge or "").upper()
    if "DOĞRULAMA KAPALI" in badge_up:
        return True
    if "UYARI" in badge_up:
        return False
    score = float(cluster.trust_score or 0.0)
    return score >= settings.min_feed_trust_score


def serialize_cluster_card(
    cluster: EventClusterModel,
    implication: Optional[UserImplicationModel] = None,
    liked_ids: Optional[Set[int]] = None,
    saved_ids: Optional[Set[int]] = None,
) -> FeedCardOut:
    claims = [
        ClaimOut(
            id=c.id,
            claim_text=c.claim_text,
            source_name=c.source_name,
            source_url=c.source_url or "",
        )
        for c in sorted(cluster.claims, key=lambda x: x.position)
    ]

    sources = [
        SourceItemOut(
            id=ri.id,
            source_name=ri.source.name if ri.source else "Kaynak",
            title=ri.title,
            url=ri.url,
            published_at=ri.published_at,
        )
        for ri in sorted(cluster.raw_items, key=lambda x: x.published_at, reverse=True)
    ]

    return FeedCardOut(
        cluster_id=cluster.id,
        headline=cluster.headline or "",
        latest_at=cluster.latest_at,
        source_count=len(sources),
        claims=claims,
        sources=sources,
        deep_dive_text=implication.deep_dive_text if implication else None,
        is_liked=(cluster.id in (liked_ids or set())),
        is_saved=(cluster.id in (saved_ids or set())),
    )


async def _load_user_interaction_sets(
    session: AsyncSession, user_id: int
) -> Tuple[Set[int], Set[int], Set[int], Dict[int, datetime]]:
    """
    Döner: (seen_ids, show_less_ids, liked_ids, saved_map[cluster_id -> saved_at])
    """
    rows = (
        await session.execute(
            select(
                UserInteractionModel.cluster_id,
                UserInteractionModel.action,
                UserInteractionModel.created_at,
            )
            .where(UserInteractionModel.user_id == user_id)
            .order_by(UserInteractionModel.created_at.asc(), UserInteractionModel.id.asc())
        )
    ).all()

    seen_ids: Set[int] = set()
    show_less_ids: Set[int] = set()
    liked_ids: Set[int] = set()
    saved_map: Dict[int, datetime] = {}

    for cid, action, created_at in rows:
        if action in ("swipe_skip", "show_less", "long_read", "open_source", "save", "like"):
            seen_ids.add(cid)
        if action == "show_less":
            show_less_ids.add(cid)
        elif action == "like":
            liked_ids.add(cid)
        elif action == "unlike":
            liked_ids.discard(cid)
        elif action == "save":
            saved_map[cid] = created_at
        elif action == "unsave":
            saved_map.pop(cid, None)

    return seen_ids, show_less_ids, liked_ids, saved_map


async def get_ranked_feed(
    session: AsyncSession,
    user: UserModel,
    limit: int = 10,
    focus_ratio: Optional[float] = None,
    exclude_ids: Optional[Set[int]] = None,
    include_seen: bool = False,
) -> FeedResponse:
    effective_focus = clamp_focus_ratio(
        focus_ratio if focus_ratio is not None else user.focus_ratio
    )

    stmt = (
        select(EventClusterModel)
        .where(EventClusterModel.headline.is_not(None))
        .options(
            selectinload(EventClusterModel.claims),
            selectinload(EventClusterModel.raw_items).selectinload(RawItemModel.source),
        )
        .order_by(EventClusterModel.latest_at.desc())
        .limit(500)
    )
    all_clusters = [
        c
        for c in (await session.execute(stmt)).scalars().all()
        if is_cluster_trust_eligible(c)
    ]
    total_synthesized = len(all_clusters)

    seen_ids, show_less_ids, liked_ids, saved_map = await _load_user_interaction_sets(
        session, user.id
    )
    saved_ids = set(saved_map.keys())

    blocked_ids = set(show_less_ids) | set(exclude_ids or set())
    if not include_seen:
        blocked_ids |= seen_ids

    total_unseen = sum(1 for c in all_clusters if c.id not in (seen_ids | show_less_ids))

    if not all_clusters:
        return FeedResponse(
            cards=[],
            focus_ratio=effective_focus,
            total_unseen=0,
            total_synthesized=0,
        )

    # Kullanıcı profil vektörü
    user_vec = (
        _to_np(user.profile_embedding)
        if user.profile_embedding is not None
        else np.zeros(1024, dtype=np.float32)
    )

    # MMR için hafif EventCluster nesneleri kur
    cluster_by_id: Dict[int, EventClusterModel] = {}
    pipeline_clusters: List[EventCluster] = []
    for cl in all_clusters:
        cluster_by_id[cl.id] = cl
        items = [
            NewsItem(
                item_id=ri.id,
                source_id=ri.source_id,
                source_name=ri.source.name if ri.source else "Kaynak",
                title=ri.title,
                url=ri.url,
                canonical_url=ri.canonical_url,
                summary_raw=ri.summary_raw or "",
                published_ts=ri.published_at.timestamp(),
                entities=set(ri.entities or []),
            )
            for ri in sorted(cl.raw_items, key=lambda x: x.published_at, reverse=True)
        ]
        pipeline_clusters.append(
            EventCluster(
                cluster_id=cl.id,
                items=items,
                centroid=_to_np(cl.centroid),
                entities=set(cl.entities or []),
                latest_ts=cl.latest_at.timestamp(),
            )
        )

    ranked_clusters, mmr_debug = rank_clusters_mmr(
        pipeline_clusters,
        user_vec=user_vec,
        seen_cluster_ids=blocked_ids,
        top_k=limit,
        focus_ratio=effective_focus,
    )

    selected_ids = [c.cluster_id for c in ranked_clusters]
    implications_by_cluster: Dict[int, UserImplicationModel] = {}
    if selected_ids:
        imp_rows = (
            await session.execute(
                select(UserImplicationModel).where(
                    UserImplicationModel.user_id == user.id,
                    UserImplicationModel.cluster_id.in_(selected_ids),
                )
            )
        ).scalars().all()
        implications_by_cluster = {imp.cluster_id: imp for imp in imp_rows}

    cards = [
        serialize_cluster_card(
            cluster=cluster_by_id[rc.cluster_id],
            implication=implications_by_cluster.get(rc.cluster_id),
            liked_ids=liked_ids,
            saved_ids=saved_ids,
        )
        for rc in ranked_clusters
    ]

    return FeedResponse(
        cards=cards,
        focus_ratio=effective_focus,
        total_unseen=total_unseen,
        total_synthesized=total_synthesized,
    )


async def generate_or_get_deep_dive(
    session: AsyncSession,
    user: UserModel,
    cluster_id: int,
    force: bool = False,
) -> Tuple[str, bool]:
    """Kaynak metinlere dayalı Analitik Derinleştirme RAG çıktısını cache'li üretir."""
    existing = (
        await session.execute(
            select(UserImplicationModel).where(
                UserImplicationModel.user_id == user.id,
                UserImplicationModel.cluster_id == cluster_id,
            )
        )
    ).scalar_one_or_none()

    if existing and existing.deep_dive_text and not force:
        return existing.deep_dive_text, True

    cluster = (
        await session.execute(
            select(EventClusterModel)
            .where(EventClusterModel.id == cluster_id)
            .options(
                selectinload(EventClusterModel.claims),
                selectinload(EventClusterModel.raw_items).selectinload(
                    RawItemModel.source
                ),
            )
        )
    ).scalar_one_or_none()

    if cluster is None or not cluster.headline:
        raise ValueError(f"Küme #{cluster_id} bulunamadı veya henüz sentezlenmedi.")

    news_items = [
        NewsItem(
            item_id=ri.id,
            source_id=ri.source_id,
            source_name=ri.source.name if ri.source else "Kaynak",
            title=ri.title,
            url=ri.url,
            canonical_url=ri.canonical_url,
            summary_raw=ri.summary_raw or "",
            published_ts=ri.published_at.timestamp(),
            full_text=ri.full_text or "",
            fetch_status=ri.fetch_status or "not_fetched",
        )
        for ri in cluster.raw_items
    ]

    # Eksik tam metin varsa çekip kaydet
    usable_sources = [it for it in news_items if it.full_text]
    if not usable_sources:
        usable_sources, _ = await asyncio.to_thread(enrich_items_texts, news_items, 4)
        item_by_id = {ri.id: ri for ri in cluster.raw_items}
        for ni in news_items:
            db_ri = item_by_id.get(ni.item_id)
            if db_ri is not None and ni.full_text:
                db_ri.full_text = ni.full_text
                db_ri.fetch_status = ni.fetch_status

    if not usable_sources:
        usable_sources = news_items[:4]

    claim_texts = [
        c.claim_text for c in sorted(cluster.claims, key=lambda x: x.position)
    ]

    def _run_deep_dive() -> str:
        client = create_llm_client()
        md, _ = synthesize_deep_dive(
            client=client,
            headline=cluster.headline or "",
            claim_texts=claim_texts,
            usable_sources=usable_sources,
            user_profile=user.focus_profile_tr,
        )
        return md

    deep_dive_text = await asyncio.to_thread(_run_deep_dive)

    stmt = (
        pg_insert(UserImplicationModel)
        .values(
            user_id=user.id,
            cluster_id=cluster_id,
            deep_dive_text=deep_dive_text,
        )
        .on_conflict_do_update(
            constraint="uq_user_implications_user_cluster",
            set_={"deep_dive_text": deep_dive_text},
        )
    )
    await session.execute(stmt)
    await session.commit()
    return deep_dive_text, False


async def search_saved_cards(
    session: AsyncSession,
    user: UserModel,
    query: str = "",
    limit: int = 30,
) -> SavedResponse:
    """
    Kaydedilen kartlarda hibrit arama:
    PostgreSQL `tsvector` FTS (`turkish` + `simple`) + `pgvector` kosinüs benzerliği.
    """
    _, _, liked_ids, saved_map = await _load_user_interaction_sets(session, user.id)
    saved_ids = list(saved_map.keys())
    clean_q = (query or "").strip()

    if not saved_ids:
        return SavedResponse(query=clean_q, total=0, cards=[])

    # Kaydedilen kümeleri ve kullanıcı çıkarımlarını yükle
    imp_rows = (
        await session.execute(
            select(UserImplicationModel).where(
                UserImplicationModel.user_id == user.id,
                UserImplicationModel.cluster_id.in_(saved_ids),
            )
        )
    ).scalars().all()
    imp_by_cluster = {imp.cluster_id: imp for imp in imp_rows}

    if not clean_q:
        clusters = (
            await session.execute(
                select(EventClusterModel)
                .where(
                    EventClusterModel.id.in_(saved_ids),
                    EventClusterModel.headline.is_not(None),
                )
                .options(
                    selectinload(EventClusterModel.claims),
                    selectinload(EventClusterModel.raw_items).selectinload(
                        RawItemModel.source
                    ),
                )
            )
        ).scalars().all()
        clusters_sorted = sorted(
            clusters,
            key=lambda c: saved_map.get(c.id, c.latest_at),
            reverse=True,
        )[:limit]
        cards = [
            serialize_cluster_card(
                cluster=cl,
                implication=imp_by_cluster.get(cl.id),
                liked_ids=liked_ids,
                saved_ids=set(saved_ids),
            )
            for cl in clusters_sorted
        ]
        return SavedResponse(query="", total=len(cards), cards=cards)

    # Hibrit Arama: Kümeleme/embedding aktifse FTS + pgvector; kapalıysa model yüklemeden FTS ile dön
    settings = get_settings()
    q_vec: Optional[List[float]] = None
    if settings.enable_clustering:
        def _encode_query(q_text: str) -> List[float]:
            embedder = get_embedder()
            vec = encode_texts(embedder, [q_text], is_query=True)[0]
            return [float(x) for x in vec.tolist()]

        try:
            q_vec = await asyncio.wait_for(
                asyncio.to_thread(_encode_query, clean_q), timeout=6.0
            )
        except Exception:
            q_vec = None

    ts_query = func.websearch_to_tsquery("turkish", clean_q).op("||")(
        func.websearch_to_tsquery("simple", clean_q)
    )
    fts_rank_expr = func.coalesce(
        func.ts_rank_cd(EventClusterModel.fts_vector, ts_query), 0.0
    ).label("fts_score")

    if q_vec is not None:
        vec_sim_expr = (1.0 - EventClusterModel.centroid.cosine_distance(q_vec)).label(
            "vec_sim"
        )
        stmt = (
            select(EventClusterModel, fts_rank_expr, vec_sim_expr)
            .where(
                EventClusterModel.id.in_(saved_ids),
                EventClusterModel.headline.is_not(None),
            )
            .options(
                selectinload(EventClusterModel.claims),
                selectinload(EventClusterModel.raw_items).selectinload(
                    RawItemModel.source
                ),
            )
        )
        rows = (await session.execute(stmt)).all()
    else:
        stmt_fts = (
            select(EventClusterModel, fts_rank_expr)
            .where(
                EventClusterModel.id.in_(saved_ids),
                EventClusterModel.headline.is_not(None),
            )
            .options(
                selectinload(EventClusterModel.claims),
                selectinload(EventClusterModel.raw_items).selectinload(
                    RawItemModel.source
                ),
            )
        )
        rows = [(cl, fts_raw, 0.0) for cl, fts_raw in (await session.execute(stmt_fts)).all()]

    q_low = clean_q.lower()
    scored: List[Tuple[float, float, float, EventClusterModel]] = []
    for cl, fts_raw, vec_raw in rows:
        fts_val = float(fts_raw or 0.0)
        vec_val = float(vec_raw or 0.0)

        # Kısmi kelime eşleşmesi için başlık/iddia/varlık içi alt dize desteği
        haystack = " ".join(
            [
                cl.headline or "",
                " ".join(c.claim_text for c in cl.claims),
                " ".join(cl.entities or []),
            ]
        ).lower()
        substr_bonus = 0.25 if q_low in haystack else 0.0

        fts_norm = min(1.0, fts_val * 2.5 + substr_bonus)
        hybrid_score = 0.45 * fts_norm + 0.55 * max(0.0, vec_val)

        if fts_val > 0.0 or substr_bonus > 0.0 or vec_val >= 0.35:
            scored.append((hybrid_score, fts_norm, vec_val, cl))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_scored = scored[:limit]

    cards = [
        serialize_cluster_card(
            cluster=cl,
            implication=imp_by_cluster.get(cl.id),
            liked_ids=liked_ids,
            saved_ids=set(saved_ids),
        )
        for _, _, _, cl in top_scored
    ]

    return SavedResponse(query=clean_q, total=len(cards), cards=cards)
