"""VERIS FastAPI genel istemci uç noktaları (cihaz bazlı oturum + rate limit)."""

from __future__ import annotations

import asyncio
import logging
import uuid
from typing import Annotated, Any

from arq.connections import ArqRedis, RedisSettings, create_pool
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from redis.exceptions import RedisError
from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from backend.config import get_settings
from backend.database import AsyncSessionLocal, get_db
from backend.models import (
    ClusterClaimModel,
    EventClusterModel,
    FeedbackReportModel,
    UserInteractionModel,
    UserModel,
)
from backend.rate_limit import enforce_rate_limit
from backend.schemas import (
    DeepDiveRequest,
    DeepDiveResponse,
    FeedbackReportRequest,
    FeedbackReportResponse,
    FeedResponse,
    InteractionCreateRequest,
    InteractionResponse,
    PipelineRunRequest,
    PipelineStatusResponse,
    ProfileOut,
    ProfileUpdateRequest,
    SavedResponse,
)
from backend.seed import get_or_create_device_user
from backend.services.feed_service import (
    generate_or_get_deep_dive,
    get_ranked_feed,
    is_cluster_trust_eligible,
    search_saved_cards,
)
from backend.services.interaction_service import record_user_interaction
from backend.worker import (
    _execute_pipeline_with_status,
    get_pipeline_status,
    set_pipeline_status,
)
from pipeline.models_cache import get_embedder
from pipeline.ranking import build_user_profile_vector, clamp_focus_ratio

router = APIRouter(prefix="/api", tags=["veris"])
logger = logging.getLogger("veris.routes")

DbSession = Annotated[AsyncSession, Depends(get_db)]

_local_pipeline_status: dict[str, Any] = {"status": "idle"}

AUTO_REFILL_COOLDOWN_KEY = "veris:pipeline:auto_refill_cooldown"
AUTO_REFILL_COOLDOWN_SEC = 90


async def get_redis_pool() -> ArqRedis | None:
    settings = get_settings()
    try:
        return await create_pool(RedisSettings.from_dsn(settings.redis_url))
    except (RedisError, OSError, TimeoutError):
        return None


async def get_current_user(request: Request, db: DbSession) -> UserModel:
    device_id = request.headers.get("x-device-id") or request.cookies.get(
        "veris_device_id"
    )
    return await get_or_create_device_user(db, device_id)


CurrentUser = Annotated[UserModel, Depends(get_current_user)]


async def _compute_and_save_user_embedding_bg(user_id: int) -> None:
    """Profil vektörünü HTTP isteğini bloklamadan arka planda hesaplar."""
    try:
        async with AsyncSessionLocal() as session:
            user = (
                await session.execute(select(UserModel).where(UserModel.id == user_id))
            ).scalar_one_or_none()
            if user is None:
                return
            texts = [
                t
                for t in (user.focus_profile_tr, user.focus_profile_en)
                if t and t.strip()
            ]
            if not texts:
                return

            def _encode() -> list[float]:
                embedder = get_embedder()
                vec = build_user_profile_vector(embedder, texts)
                return [float(x) for x in vec.tolist()]

            emb = await asyncio.to_thread(_encode)
            user.profile_embedding = emb
            await session.commit()
    except (SQLAlchemyError, OSError, RuntimeError, ValueError) as e:
        logger.warning("Arka plan profil vektörü hesaplanamadı: %s", e)


async def run_local_bg_pipeline(
    job_id: str, max_synthesize: int | None
) -> None:
    global _local_pipeline_status
    redis = await get_redis_pool()
    try:
        result = await _execute_pipeline_with_status(
            redis=redis,
            job_id=job_id,
            mode="background_task",
            max_synthesize=max_synthesize,
        )
        _local_pipeline_status = {
            "status": "completed",
            "job_id": job_id,
            "mode": "background_task",
            "message": "Akış güncellendi.",
            "result": result,
        }
    except (SQLAlchemyError, RedisError, OSError, RuntimeError, ValueError) as e:
        logger.exception("Yerel arka plan boru hattı hata verdi")
        _local_pipeline_status = {
            "status": "failed",
            "job_id": job_id,
            "mode": "background_task",
            "message": "Güncelleme sırasında bir sorun oluştu.",
            "error": str(e),
        }
    finally:
        if redis is not None:
            await redis.aclose()


async def enqueue_or_run_pipeline(
    background_tasks: BackgroundTasks,
    max_synthesize: int | None = None,
    mode_label: str = "manual",
) -> PipelineStatusResponse:
    global _local_pipeline_status
    settings = get_settings()
    target_max = max_synthesize or settings.pipeline_max_synthesize_per_run
    redis = await get_redis_pool()
    try:
        current = await get_pipeline_status(redis) if redis else _local_pipeline_status
        if current.get("status") in ("running", "queued"):
            return PipelineStatusResponse(**current)

        if redis is not None and (
            await redis.exists("arq:queue:health-check")
            or await redis.exists("arq:health-check")
        ):
            job = await redis.enqueue_job(
                "run_pipeline_job", max_synthesize=target_max
            )
            job_id = job.job_id if job else f"arq-{uuid.uuid4().hex[:8]}"
            queued_state = {
                "status": "queued",
                "job_id": job_id,
                "mode": mode_label,
                "message": "Yeni haberler hazırlanıyor...",
            }
            await set_pipeline_status(redis, queued_state)
            return PipelineStatusResponse(**queued_state)

        job_id = f"bg-{uuid.uuid4().hex[:8]}"
        queued_state = {
            "status": "queued",
            "job_id": job_id,
            "mode": mode_label,
            "message": "Yeni haberler hazırlanıyor...",
        }
        _local_pipeline_status = queued_state
        if redis is not None:
            await set_pipeline_status(redis, queued_state)
        background_tasks.add_task(run_local_bg_pipeline, job_id, target_max)
        return PipelineStatusResponse(**queued_state)
    finally:
        if redis is not None:
            await redis.aclose()


async def _maybe_trigger_auto_refill(
    background_tasks: BackgroundTasks,
) -> tuple[bool, bool]:
    settings = get_settings()
    redis = await get_redis_pool()
    try:
        current = await get_pipeline_status(redis) if redis else _local_pipeline_status
        if current.get("status") in ("running", "queued"):
            return False, True

        if redis is not None:
            if await redis.exists(AUTO_REFILL_COOLDOWN_KEY):
                return False, False
            await redis.set(AUTO_REFILL_COOLDOWN_KEY, "1", ex=AUTO_REFILL_COOLDOWN_SEC)
    finally:
        if redis is not None:
            await redis.aclose()

    await enqueue_or_run_pipeline(
        background_tasks,
        max_synthesize=settings.pipeline_max_synthesize_per_run,
        mode_label="auto_refill",
    )
    return True, True


@router.get("/health")
async def health_check(db: DbSession) -> dict[str, Any]:
    db_ok = False
    pgvector_ok = False
    redis_ok = False
    worker_alive = False

    try:
        await db.execute(text("SELECT 1"))
        db_ok = True
        ext = (
            await db.execute(
                text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
            )
        ).scalar_one_or_none()
        pgvector_ok = ext == "vector"
    except (SQLAlchemyError, OSError):
        db_ok = False

    redis = await get_redis_pool()
    if redis is not None:
        try:
            await redis.ping()
            redis_ok = True
            worker_alive = bool(
                await redis.exists("arq:queue:health-check")
                or await redis.exists("arq:health-check")
            )
        finally:
            await redis.aclose()

    return {
        "status": "ok" if (db_ok and pgvector_ok) else "degraded",
        "postgres": db_ok,
        "pgvector": pgvector_ok,
        "redis": redis_ok,
        "arq_worker_active": worker_alive,
    }


@router.get("/feed", response_model=FeedResponse)
async def get_feed(
    request: Request,
    background_tasks: BackgroundTasks,
    user: CurrentUser,
    db: DbSession,
    limit: int = Query(default=50, ge=1, le=100),
    focus_ratio: float | None = Query(default=None, ge=0.5, le=1.0),
    include_seen: bool = Query(default=False),
    exclude_ids: str | None = Query(default=None),
) -> FeedResponse:
    await enforce_rate_limit(request, "feed", limit=120, window_sec=60)
    settings = get_settings()

    if (
        settings.enable_clustering
        and user.profile_embedding is None
        and user.focus_profile_tr
    ):
        background_tasks.add_task(_compute_and_save_user_embedding_bg, user.id)

    parsed_excludes: set[int] = set()
    if exclude_ids:
        for tok in exclude_ids.split(","):
            tok = tok.strip()
            if tok.isdigit():
                parsed_excludes.add(int(tok))

    feed = await get_ranked_feed(
        session=db,
        user=user,
        limit=limit,
        focus_ratio=focus_ratio,
        exclude_ids=parsed_excludes,
        include_seen=include_seen,
    )

    remaining_after_exclude = max(0, feed.total_unseen - len(parsed_excludes))
    if not include_seen and (
        feed.total_unseen <= settings.feed_auto_refill_threshold
        or remaining_after_exclude <= settings.feed_auto_refill_threshold
        or len(feed.cards) <= settings.feed_auto_refill_threshold
    ):
        triggered, running = await _maybe_trigger_auto_refill(background_tasks)
        feed.refill_triggered = triggered
        feed.pipeline_running = running
    else:
        redis = await get_redis_pool()
        try:
            st = await get_pipeline_status(redis) if redis else _local_pipeline_status
            feed.pipeline_running = st.get("status") in ("running", "queued")
        finally:
            if redis is not None:
                await redis.aclose()

    return feed


@router.post("/cards/{cluster_id}/deep-dive", response_model=DeepDiveResponse)
async def create_or_get_deep_dive(
    cluster_id: int,
    request: Request,
    user: CurrentUser,
    db: DbSession,
    body: DeepDiveRequest | None = None,
) -> DeepDiveResponse:
    await enforce_rate_limit(request, "deep_dive", limit=15, window_sec=300)
    force = body.force if body else False
    try:
        deep_dive_text, cached = await generate_or_get_deep_dive(
            session=db, user=user, cluster_id=cluster_id, force=force
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail="İçerik bulunamadı.") from e
    except Exception as e:
        logger.warning("Derinleştirme üretilemedi (küme %s): %s", cluster_id, e)
        raise HTTPException(
            status_code=502, detail="Derinleştirme şu an oluşturulamadı."
        ) from e

    return DeepDiveResponse(
        cluster_id=cluster_id,
        deep_dive_text=deep_dive_text,
        cached=cached,
    )


@router.post("/interactions", response_model=InteractionResponse)
async def post_interaction(
    body: InteractionCreateRequest,
    request: Request,
    user: CurrentUser,
    db: DbSession,
) -> InteractionResponse:
    await enforce_rate_limit(request, "interactions", limit=180, window_sec=60)
    try:
        interaction, weight, profile_updated = await record_user_interaction(
            session=db,
            user=user,
            cluster_id=body.cluster_id,
            action=body.action,
            dwell_ms=body.dwell_ms,
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail="İçerik bulunamadı.") from e

    return InteractionResponse(
        id=interaction.id,
        cluster_id=interaction.cluster_id,
        action=interaction.action,
        dwell_ms=interaction.dwell_ms,
        weight_applied=weight,
        profile_updated=profile_updated,
        created_at=interaction.created_at,
    )


@router.get("/saved", response_model=SavedResponse)
async def get_saved_cards(
    request: Request,
    user: CurrentUser,
    db: DbSession,
    q: str = Query(default="", max_length=300),
    limit: int = Query(default=30, ge=1, le=100),
) -> SavedResponse:
    await enforce_rate_limit(request, "saved", limit=90, window_sec=60)
    return await search_saved_cards(session=db, user=user, query=q, limit=limit)


@router.post("/cards/{cluster_id}/report", response_model=FeedbackReportResponse)
async def report_card(
    cluster_id: int,
    body: FeedbackReportRequest,
    request: Request,
    user: CurrentUser,
    db: DbSession,
) -> FeedbackReportResponse:
    await enforce_rate_limit(request, "report", limit=10, window_sec=600)
    cluster = (
        await db.execute(
            select(EventClusterModel).where(EventClusterModel.id == cluster_id)
        )
    ).scalar_one_or_none()
    if cluster is None:
        raise HTTPException(status_code=404, detail="İçerik bulunamadı.")

    if body.claim_id is not None:
        claim = (
            await db.execute(
                select(ClusterClaimModel).where(
                    ClusterClaimModel.id == body.claim_id,
                    ClusterClaimModel.cluster_id == cluster_id,
                )
            )
        ).scalar_one_or_none()
        if claim is None:
            raise HTTPException(status_code=404, detail="Seçilen madde bulunamadı.")

    report = FeedbackReportModel(
        user_id=user.id,
        cluster_id=cluster_id,
        claim_id=body.claim_id,
        reason=body.reason.strip(),
        trust_score_at_report=cluster.trust_score,
    )
    db.add(report)
    await db.commit()
    await db.refresh(report)

    return FeedbackReportResponse(
        id=report.id,
        cluster_id=report.cluster_id,
        claim_id=report.claim_id,
        reason=report.reason,
        trust_score_at_report=report.trust_score_at_report,
        created_at=report.created_at,
    )


async def _serialize_profile(db: AsyncSession, user: UserModel) -> ProfileOut:
    all_synth = (
        await db.execute(
            select(EventClusterModel).where(EventClusterModel.headline.is_not(None))
        )
    ).scalars().all()
    eligible_count = sum(1 for c in all_synth if is_cluster_trust_eligible(c))
    total_interactions = (
        await db.execute(
            select(func.count(UserInteractionModel.id)).where(
                UserInteractionModel.user_id == user.id
            )
        )
    ).scalar_one()

    return ProfileOut(
        user_id=user.id,
        onboarded=bool(user.onboarded),
        focus_profile=user.focus_profile_tr,
        focus_ratio=round(float(user.focus_ratio), 2),
        stats={
            "synthesized_cards": int(eligible_count),
            "interactions": int(total_interactions),
        },
    )


@router.get("/profile", response_model=ProfileOut)
async def get_profile(
    request: Request,
    user: CurrentUser,
    db: DbSession,
) -> ProfileOut:
    await enforce_rate_limit(request, "profile_get", limit=120, window_sec=60)
    return await _serialize_profile(db, user)


@router.put("/profile", response_model=ProfileOut)
async def update_profile(
    body: ProfileUpdateRequest,
    request: Request,
    background_tasks: BackgroundTasks,
    user: CurrentUser,
    db: DbSession,
) -> ProfileOut:
    await enforce_rate_limit(request, "profile_put", limit=20, window_sec=300)
    profile_text_changed = False

    if body.focus_profile is not None:
        cleaned = body.focus_profile.strip()
        if cleaned:
            if cleaned != user.focus_profile_tr:
                user.focus_profile_tr = cleaned
                user.focus_profile_en = ""
                profile_text_changed = True
            user.onboarded = True

    if body.focus_ratio is not None:
        user.focus_ratio = clamp_focus_ratio(body.focus_ratio)

    await db.commit()
    await db.refresh(user)

    settings = get_settings()
    if settings.enable_clustering and (
        profile_text_changed or (user.focus_profile_tr and user.profile_embedding is None)
    ):
        background_tasks.add_task(_compute_and_save_user_embedding_bg, user.id)

    return await _serialize_profile(db, user)


@router.post("/pipeline/run", response_model=PipelineStatusResponse)
async def trigger_pipeline_run(
    request: Request,
    background_tasks: BackgroundTasks,
    body: PipelineRunRequest | None = None,
) -> PipelineStatusResponse:
    await enforce_rate_limit(request, "pipeline_run", limit=3, window_sec=300)
    max_synth = body.max_synthesize if body else None
    return await enqueue_or_run_pipeline(
        background_tasks, max_synthesize=max_synth, mode_label="manual"
    )


@router.get("/pipeline/status", response_model=PipelineStatusResponse)
async def get_pipeline_run_status(request: Request) -> PipelineStatusResponse:
    await enforce_rate_limit(request, "pipeline_status", limit=120, window_sec=60)
    redis = await get_redis_pool()
    try:
        if redis is not None:
            data = await get_pipeline_status(redis)
            return PipelineStatusResponse(**data)
        return PipelineStatusResponse(**_local_pipeline_status)
    finally:
        if redis is not None:
            await redis.aclose()
