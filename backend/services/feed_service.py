"""
Akış sıralama (MMR) ve kaydedilen kartlarda düz kelime araması.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
from sqlalchemy import and_, func, not_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer, selectinload

from backend.config import get_settings
from backend.models import (
    EventClusterModel,
    RawItemModel,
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
from pipeline.ranking import rank_clusters_mmr
from pipeline.schemas import EventCluster, NewsItem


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


def trust_eligible_sql_condition() -> Any:
    """`is_cluster_trust_eligible` kuralının SQL karşılığı (belleğe tüm satırları çekmeden filtreler)."""
    settings = get_settings()
    base = EventClusterModel.headline.is_not(None)
    if not settings.enable_verification:
        return base
    badge = func.coalesce(EventClusterModel.trust_badge, "")
    score = func.coalesce(EventClusterModel.trust_score, 0.0)
    return and_(
        base,
        or_(
            badge.contains("DOĞRULAMA KAPALI"),
            and_(
                not_(badge.contains("UYARI")),
                score >= settings.min_feed_trust_score,
            ),
        ),
    )


def serialize_cluster_card(
    cluster: EventClusterModel,
    liked_ids: set[int] | None = None,
    saved_ids: set[int] | None = None,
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
        is_liked=(cluster.id in (liked_ids or set())),
        is_saved=(cluster.id in (saved_ids or set())),
    )


async def _load_user_interaction_sets(
    session: AsyncSession, user_id: int
) -> tuple[set[int], set[int], set[int], dict[int, datetime]]:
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
            .order_by(
                UserInteractionModel.created_at.asc(), UserInteractionModel.id.asc()
            )
        )
    ).all()

    seen_ids: set[int] = set()
    show_less_ids: set[int] = set()
    liked_ids: set[int] = set()
    saved_map: dict[int, datetime] = {}

    for cid, action, created_at in rows:
        if action in (
            "swipe_skip",
            "show_less",
            "long_read",
            "open_source",
            "save",
            "like",
        ):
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
    exclude_ids: set[int] | None = None,
    include_seen: bool = False,
) -> FeedResponse:
    stmt = (
        select(EventClusterModel)
        .where(trust_eligible_sql_condition())
        .options(
            defer(EventClusterModel.verification_meta),
            selectinload(EventClusterModel.raw_items).selectinload(RawItemModel.source),
        )
        .order_by(EventClusterModel.latest_at.desc())
        .limit(500)
    )
    all_clusters = list((await session.execute(stmt)).scalars().all())
    total_synthesized = len(all_clusters)

    seen_ids, show_less_ids, liked_ids, saved_map = await _load_user_interaction_sets(
        session, user.id
    )
    saved_ids = set(saved_map.keys())

    blocked_ids = set(show_less_ids) | set(exclude_ids or set())
    if not include_seen:
        blocked_ids |= seen_ids

    total_unseen = sum(
        1 for c in all_clusters if c.id not in (seen_ids | show_less_ids)
    )

    if not all_clusters:
        return FeedResponse(
            cards=[],
            total_unseen=0,
            total_synthesized=0,
        )

    # Kümeleme/embedding aktifken profil vektörü henüz hazır değilse filtresiz haber sızdırma
    settings = get_settings()
    if settings.enable_clustering and user.profile_embedding is None:
        return FeedResponse(
            cards=[],
            total_unseen=total_unseen,
            total_synthesized=total_synthesized,
        )

    # Kullanıcı profil vektörü
    user_vec = (
        _to_np(user.profile_embedding)
        if user.profile_embedding is not None
        else np.zeros(1024, dtype=np.float32)
    )

    # MMR için hafif EventCluster nesneleri kur
    cluster_by_id: dict[int, EventClusterModel] = {}
    pipeline_clusters: list[EventCluster] = []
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
                centroid=(
                    _to_np(cl.centroid)
                    if cl.centroid is not None
                    else np.zeros(1024, dtype=np.float32)
                ),
                entities=set(cl.entities or []),
                latest_ts=cl.latest_at.timestamp(),
            )
        )

    ranked_clusters, _ = rank_clusters_mmr(
        pipeline_clusters,
        user_vec=user_vec,
        seen_cluster_ids=blocked_ids,
        top_k=limit,
    )

    selected_ids = [c.cluster_id for c in ranked_clusters]
    selected_with_claims: dict[int, EventClusterModel] = {}
    if selected_ids:
        claims_rows = (
            (
                await session.execute(
                    select(EventClusterModel)
                    .where(EventClusterModel.id.in_(selected_ids))
                    .options(
                        defer(EventClusterModel.verification_meta),
                        selectinload(EventClusterModel.claims),
                        selectinload(EventClusterModel.raw_items).selectinload(
                            RawItemModel.source
                        ),
                    )
                )
            )
            .scalars()
            .all()
        )
        selected_with_claims = {cl.id: cl for cl in claims_rows}

    cards = [
        serialize_cluster_card(
            cluster=selected_with_claims.get(
                rc.cluster_id, cluster_by_id[rc.cluster_id]
            ),
            liked_ids=liked_ids,
            saved_ids=saved_ids,
        )
        for rc in ranked_clusters
    ]

    return FeedResponse(
        cards=cards,
        total_unseen=total_unseen,
        total_synthesized=total_synthesized,
    )


async def search_saved_cards(
    session: AsyncSession,
    user: UserModel,
    query: str = "",
    limit: int = 30,
) -> SavedResponse:
    """Kaydedilen kartlarda basit düz kelime araması (başlık, iddia ve varlıklar)."""
    _, _, liked_ids, saved_map = await _load_user_interaction_sets(session, user.id)
    saved_ids = list(saved_map.keys())
    clean_q = (query or "").strip()

    if not saved_ids:
        return SavedResponse(query=clean_q, total=0, cards=[])

    clusters = (
        (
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
        )
        .scalars()
        .all()
    )

    if clean_q:
        q_norm = _tr_lower(clean_q)
        clusters = [
            cl
            for cl in clusters
            if q_norm
            in _tr_lower(
                " ".join(
                    [
                        cl.headline or "",
                        " ".join(c.claim_text for c in cl.claims),
                        " ".join(cl.entities or []),
                    ]
                )
            )
        ]

    clusters_sorted = sorted(
        clusters,
        key=lambda c: saved_map.get(c.id, c.latest_at),
        reverse=True,
    )[:limit]

    cards = [
        serialize_cluster_card(
            cluster=cl,
            liked_ids=liked_ids,
            saved_ids=set(saved_ids),
        )
        for cl in clusters_sorted
    ]
    return SavedResponse(query=clean_q, total=len(cards), cards=cards)


def _tr_lower(text: str) -> str:
    return text.replace("İ", "i").replace("I", "ı").lower()
