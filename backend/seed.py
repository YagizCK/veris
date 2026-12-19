"""Varsayılan kaynakları ve cihaz bazlı otomatik kullanıcı oturumlarını yöneten modül."""

from __future__ import annotations

import asyncio
import re
from typing import Optional, Tuple

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models import SourceModel, UserModel
from pipeline.config import (
    DEFAULT_RSS_FEEDS,
    DEFAULT_USER_FOCUS_PROFILE_EN,
    DEFAULT_USER_FOCUS_PROFILE_TR,
    FOCUS_RATIO,
    HN_ALGOLIA_RECENT_URL,
    HN_ALGOLIA_URL,
)
from pipeline.models_cache import get_embedder
from pipeline.ranking import build_user_profile_vector

_DEVICE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")


def sanitize_device_id(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    cleaned = raw.strip()
    return cleaned if _DEVICE_ID_RE.match(cleaned) else None


def _compute_profile_embedding(profile_tr: str, profile_en: str) -> list[float]:
    embedder = get_embedder()
    texts = [t for t in (profile_tr, profile_en) if t and t.strip()]
    vec = build_user_profile_vector(embedder, texts)
    return [float(x) for x in vec.tolist()]


async def ensure_default_sources(session: AsyncSession) -> int:
    existing_urls = set(
        (await session.execute(select(SourceModel.url))).scalars().all()
    )
    desired_sources = [
        (name, "rss", url) for name, url in DEFAULT_RSS_FEEDS
    ] + [
        ("Hacker News", "hn_algolia", HN_ALGOLIA_URL),
        ("Hacker News Popular", "hn_algolia", HN_ALGOLIA_RECENT_URL),
    ]

    old_hn_url = "https://hn.algolia.com/api/v1/search?tags=front_page&hitsPerPage=10"
    changed = False
    if old_hn_url in existing_urls and HN_ALGOLIA_URL not in existing_urls:
        old_row = (
            await session.execute(
                select(SourceModel).where(SourceModel.url == old_hn_url)
            )
        ).scalar_one_or_none()
        if old_row is not None:
            old_row.url = HN_ALGOLIA_URL
            existing_urls.discard(old_hn_url)
            existing_urls.add(HN_ALGOLIA_URL)
            changed = True

    created_sources = 0
    for name, src_type, url in desired_sources:
        if url not in existing_urls:
            session.add(
                SourceModel(name=name, type=src_type, url=url, is_active=True)
            )
            existing_urls.add(url)
            created_sources += 1
            changed = True

    if changed:
        await session.commit()
    return created_sources


async def ensure_default_seed(
    session: AsyncSession, compute_embedding: bool = False
) -> Tuple[UserModel, int]:
    """Sunucu varsayılan kaynaklarını ve genel sistem kullanıcısını hazırlar."""
    created_sources = await ensure_default_sources(session)

    user = (
        await session.execute(
            select(UserModel)
            .where(UserModel.device_id.is_(None))
            .order_by(UserModel.id.asc())
            .limit(1)
        )
    ).scalar_one_or_none()

    if user is None:
        user = UserModel(
            device_id=None,
            onboarded=True,
            focus_profile_tr=DEFAULT_USER_FOCUS_PROFILE_TR,
            focus_profile_en=DEFAULT_USER_FOCUS_PROFILE_EN,
            profile_embedding=None,
            focus_ratio=FOCUS_RATIO,
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)

    if compute_embedding and user.profile_embedding is None:
        emb = await asyncio.to_thread(
            _compute_profile_embedding,
            user.focus_profile_tr,
            user.focus_profile_en,
        )
        user.profile_embedding = emb
        await session.commit()
        await session.refresh(user)

    return user, created_sources


async def get_or_create_device_user(
    session: AsyncSession, raw_device_id: Optional[str]
) -> UserModel:
    """
    `X-Device-Id` başlığına göre cihaza özel izole kullanıcı oturumu döner.
    Yeni cihazlar `onboarded=False` ile başlar ve ilk açılışta odak seçer.
    """
    device_id = sanitize_device_id(raw_device_id)
    if device_id is None:
        user, _ = await ensure_default_seed(session, compute_embedding=False)
        return user

    user = (
        await session.execute(
            select(UserModel).where(UserModel.device_id == device_id)
        )
    ).scalar_one_or_none()
    if user is not None:
        return user

    # Eşzamanlı ilk isteklerde yarış durumunu önlemek için ON CONFLICT DO NOTHING
    stmt = (
        pg_insert(UserModel)
        .values(
            device_id=device_id,
            onboarded=False,
            focus_profile_tr="",
            focus_profile_en="",
            focus_ratio=FOCUS_RATIO,
        )
        .on_conflict_do_nothing(index_elements=["device_id"])
    )
    await session.execute(stmt)
    await session.commit()

    user = (
        await session.execute(
            select(UserModel).where(UserModel.device_id == device_id)
        )
    ).scalar_one()
    return user
