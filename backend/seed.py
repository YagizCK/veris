"""Varsayılan kaynakları ve cihaz bazlı otomatik kullanıcı oturumlarını yöneten modül."""

from __future__ import annotations

import asyncio
import re

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from backend.models import SourceModel, UserModel
from pipeline.config import (
    DEFAULT_RSS_FEEDS,
    DEFAULT_USER_FOCUS_PROFILE_TR,
    HN_ALGOLIA_RECENT_URL,
    HN_ALGOLIA_URL,
)
from pipeline.models_cache import get_embedder
from pipeline.ranking import build_user_profile_vector

_DEVICE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")


def sanitize_device_id(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    return cleaned if _DEVICE_ID_RE.match(cleaned) else None


def _compute_profile_embedding(profile_tr: str) -> list[float]:
    embedder = get_embedder()
    vec = build_user_profile_vector(embedder, [profile_tr])
    return [float(x) for x in vec.tolist()]


async def ensure_default_sources(session: AsyncSession) -> int:
    existing_urls = set(
        (await session.execute(select(SourceModel.url))).scalars().all()
    )
    desired_sources = [(name, "rss", url) for name, url in DEFAULT_RSS_FEEDS] + [
        ("Hacker News", "hn_algolia", HN_ALGOLIA_URL),
        ("Hacker News Popular", "hn_algolia", HN_ALGOLIA_RECENT_URL),
    ]

    created_sources = 0
    for name, src_type, url in desired_sources:
        if url not in existing_urls:
            session.add(SourceModel(name=name, type=src_type, url=url, is_active=True))
            existing_urls.add(url)
            created_sources += 1

    if created_sources:
        await session.commit()
    return created_sources


async def ensure_default_seed(
    session: AsyncSession, compute_embedding: bool = False
) -> tuple[UserModel, int]:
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
            profile_embedding=None,
        )
        session.add(user)
        await session.commit()
        await session.refresh(user)

    if compute_embedding and user.profile_embedding is None:
        emb = await asyncio.to_thread(
            _compute_profile_embedding,
            user.focus_profile_tr,
        )
        user.profile_embedding = emb
        await session.commit()
        await session.refresh(user)

    return user, created_sources


async def get_or_create_device_user(
    session: AsyncSession, raw_device_id: str | None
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
        await session.execute(select(UserModel).where(UserModel.device_id == device_id))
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
        )
        .on_conflict_do_nothing(index_elements=["device_id"])
    )
    await session.execute(stmt)
    await session.commit()

    return (
        await session.execute(select(UserModel).where(UserModel.device_id == device_id))
    ).scalar_one()
