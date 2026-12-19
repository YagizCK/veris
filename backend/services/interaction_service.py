"""Kullanıcı etkileşim kaydı ve EMA profil vektörü güncelleme servisi."""

from __future__ import annotations

import asyncio
from typing import Tuple

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import get_settings
from backend.models import EventClusterModel, UserInteractionModel, UserModel
from pipeline.config import EMA_ALPHA, INTERACTION_WEIGHTS
from pipeline.models_cache import get_embedder
from pipeline.ranking import apply_interaction_ema, build_user_profile_vector


def _build_base_profile_vec(profile_tr: str, profile_en: str) -> np.ndarray:
    embedder = get_embedder()
    return build_user_profile_vector(embedder, [profile_tr, profile_en])


async def record_user_interaction(
    session: AsyncSession,
    user: UserModel,
    cluster_id: int,
    action: str,
    dwell_ms: int | None = None,
) -> Tuple[UserInteractionModel, float, bool]:
    """
    Etkileşimi `user_interactions` tablosuna kaydeder ve ağırlığı sıfırdan farklıysa
    kullanıcının `profile_embedding` vektörünü EMA ile günceller.
    (`swipe_skip` ağırlığı 0.0 -> nötr; profil vektörünü değiştirmez.)
    """
    cluster = (
        await session.execute(
            select(EventClusterModel).where(EventClusterModel.id == cluster_id)
        )
    ).scalar_one_or_none()
    if cluster is None:
        raise ValueError(f"Küme #{cluster_id} bulunamadı.")

    interaction = UserInteractionModel(
        user_id=user.id,
        cluster_id=cluster_id,
        action=action,
        dwell_ms=dwell_ms,
    )
    session.add(interaction)

    weight = float(INTERACTION_WEIGHTS.get(action, 0.0))
    profile_updated = False

    settings = get_settings()
    if (
        settings.enable_clustering
        and weight != 0.0
        and cluster.centroid is not None
        and user.profile_embedding is not None
    ):
        current_vec = np.asarray(user.profile_embedding, dtype=np.float32)
        cluster_vec = np.asarray(cluster.centroid, dtype=np.float32)
        updated_vec = apply_interaction_ema(
            current_vec, cluster_vec, action=action, ema_alpha=EMA_ALPHA
        )
        user.profile_embedding = [float(x) for x in updated_vec.tolist()]
        profile_updated = True

    await session.commit()
    await session.refresh(interaction)
    return interaction, weight, profile_updated
