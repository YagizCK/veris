"""VERIS FastAPI genel istemci uç noktaları (cihaz bazlı oturum)."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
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
from backend.schemas import (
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
    get_ranked_feed,
    search_saved_cards,
    trust_eligible_sql_condition,
)
from backend.services.interaction_service import record_user_interaction
from backend.services.pipeline_runner import run_incremental_pipeline
from pipeline.models_cache import get_embedder
from pipeline.ranking import build_user_profile_vector, expand_profile_texts

router = APIRouter(prefix="/api", tags=["veris"])
logger = logging.getLogger("veris.routes")

DbSession = Annotated[AsyncSession, Depends(get_db)]

_local_pipeline_status: dict[str, Any] = {"status": "idle"}
_auto_refill_until: float = 0.0
_no_more_news: bool = False
AUTO_REFILL_COOLDOWN_SEC = 90
_embedding_in_flight: set[int] = set()


def get_local_pipeline_status() -> dict[str, Any]:
    return dict(_local_pipeline_status)


def is_pipeline_running() -> bool:
    return _local_pipeline_status.get("status") in ("running", "queued")


async def get_current_user(request: Request, db: DbSession) -> UserModel:
    device_id = request.headers.get("x-device-id") or request.cookies.get(
        "veris_device_id"
    )
    return await get_or_create_device_user(db, device_id)


CurrentUser = Annotated[UserModel, Depends(get_current_user)]


async def _compute_and_save_user_embedding_bg(user_id: int) -> None:
    """Profil vektörünü DB bağlantısını tutmadan ve tekrarlı çalıştırmadan arka planda hesaplar."""
    if user_id in _embedding_in_flight:
        return
    _embedding_in_flight.add(user_id)
    try:
        async with AsyncSessionLocal() as session:
            profile_text = (
                await session.execute(
                    select(UserModel.focus_profile_tr).where(UserModel.id == user_id)
                )
            ).scalar_one_or_none()
        if not profile_text or not profile_text.strip():
            return

        def _encode() -> list[float]:
            embedder = get_embedder()
            expanded = expand_profile_texts(profile_text)
            vec = build_user_profile_vector(embedder, expanded)
            return [float(x) for x in vec.tolist()]

        emb = await asyncio.to_thread(_encode)

        async with AsyncSessionLocal() as session:
            user = (
                await session.execute(select(UserModel).where(UserModel.id == user_id))
            ).scalar_one_or_none()
            if user is None:
                return
            user.profile_embedding = emb
            await session.commit()
    except (SQLAlchemyError, OSError, RuntimeError, ValueError) as e:
        logger.warning("Arka plan profil vektörü hesaplanamadı: %s", e)
    finally:
        _embedding_in_flight.discard(user_id)


async def run_local_bg_pipeline(
    job_id: str, max_synthesize: int | None, mode: str = "background_task"
) -> None:
    global _local_pipeline_status, _no_more_news, _auto_refill_until
    base_state: dict[str, Any] = {
        "status": "running",
        "job_id": job_id,
        "mode": mode,
        "started_at": datetime.now(UTC).isoformat(),
        "finished_at": None,
        "message": "Güncelleme başlatıldı...",
        "result": None,
        "error": None,
    }
    _local_pipeline_status = base_state
    _no_more_news = False

    async def on_progress(info: dict[str, Any]) -> None:
        global _local_pipeline_status
        _local_pipeline_status = {
            **base_state,
            "message": info.get("message", base_state["message"]),
        }

    try:
        result = await run_incremental_pipeline(
            max_synthesize=max_synthesize, progress_cb=on_progress
        )
        pending_left = int(result.get("pending_clusters_remaining", 0))
        got_new = int(result.get("fetched_new_items", 0)) > 0
        made_cards = int(result.get("synthesized_cards_this_run", 0)) > 0
        quota_hit = bool(result.get("quota_exhausted", False))
        unreachable = bool(result.get("llm_unreachable", False))
        if quota_hit:
            retry_sec = float(result.get("quota_retry_after_sec") or 3600.0)
            _auto_refill_until = time.monotonic() + max(3600.0, min(86400.0, retry_sec))
            _no_more_news = False
            msg = "LLM kotası doldu; kota yenilenince otomatik tekrar denenecek."
        elif unreachable:
            _auto_refill_until = time.monotonic() + 300.0
            _no_more_news = False
            msg = "LLM sunucusuna bağlanılamadı; sunucu açılınca otomatik tekrar denenecek."
        else:
            _no_more_news = not got_new and not made_cards and pending_left == 0
            msg = (
                f"{result['synthesized_cards_this_run']} yeni haber eklendi."
                if made_cards
                else (
                    "Yeni haberler hazırlanmaya devam ediyor..."
                    if pending_left > 0
                    else "Şu an yeni haber yok."
                )
            )
        _local_pipeline_status = {
            **base_state,
            "status": "completed",
            "finished_at": datetime.now(UTC).isoformat(),
            "message": msg,
            "result": result,
        }
    except Exception as e:
        logger.exception("Arka plan boru hattı hata verdi")
        _local_pipeline_status = {
            **base_state,
            "status": "failed",
            "finished_at": datetime.now(UTC).isoformat(),
            "message": "Güncelleme sırasında bir sorun oluştu.",
            "error": str(e),
        }


async def enqueue_or_run_pipeline(
    background_tasks: BackgroundTasks,
    max_synthesize: int | None = None,
    mode_label: str = "manual",
) -> PipelineStatusResponse:
    global _local_pipeline_status, _no_more_news
    settings = get_settings()
    target_max = max_synthesize or settings.pipeline_max_synthesize_per_run
    if is_pipeline_running():
        return PipelineStatusResponse(**_local_pipeline_status)

    if mode_label in ("manual", "admin"):
        _no_more_news = False

    job_id = f"bg-{uuid.uuid4().hex[:8]}"
    queued_state = {
        "status": "queued",
        "job_id": job_id,
        "mode": mode_label,
        "message": "Yeni haberler hazırlanıyor...",
    }
    _local_pipeline_status = queued_state
    background_tasks.add_task(run_local_bg_pipeline, job_id, target_max, mode_label)
    return PipelineStatusResponse(**queued_state)


async def _maybe_trigger_auto_refill(
    background_tasks: BackgroundTasks,
) -> tuple[bool, bool]:
    global _auto_refill_until
    settings = get_settings()
    if is_pipeline_running():
        return False, True
    if _no_more_news:
        return False, False

    now = time.monotonic()
    if now < _auto_refill_until:
        return False, False
    _auto_refill_until = now + AUTO_REFILL_COOLDOWN_SEC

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

    return {
        "status": "ok" if (db_ok and pgvector_ok) else "degraded",
        "postgres": db_ok,
        "pgvector": pgvector_ok,
    }


@router.get("/feed", response_model=FeedResponse)
async def get_feed(
    background_tasks: BackgroundTasks,
    user: CurrentUser,
    db: DbSession,
    limit: int = Query(default=50, ge=1, le=100),
    include_seen: bool = Query(default=False),
    exclude_ids: str | None = Query(default=None),
) -> FeedResponse:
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
        feed.pipeline_running = is_pipeline_running()
    feed.no_more_news = _no_more_news and not feed.pipeline_running

    return feed


@router.post("/interactions", response_model=InteractionResponse)
async def post_interaction(
    body: InteractionCreateRequest,
    user: CurrentUser,
    db: DbSession,
) -> InteractionResponse:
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
    user: CurrentUser,
    db: DbSession,
    q: str = Query(default="", max_length=300),
    limit: int = Query(default=30, ge=1, le=100),
) -> SavedResponse:
    return await search_saved_cards(session=db, user=user, query=q, limit=limit)


@router.post("/cards/{cluster_id}/report", response_model=FeedbackReportResponse)
async def report_card(
    cluster_id: int,
    body: FeedbackReportRequest,
    user: CurrentUser,
    db: DbSession,
) -> FeedbackReportResponse:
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
    eligible_count = (
        await db.execute(
            select(func.count(EventClusterModel.id)).where(
                trust_eligible_sql_condition()
            )
        )
    ).scalar_one()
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
        stats={
            "synthesized_cards": int(eligible_count),
            "interactions": int(total_interactions),
        },
    )


@router.get("/profile", response_model=ProfileOut)
async def get_profile(
    user: CurrentUser,
    db: DbSession,
) -> ProfileOut:
    return await _serialize_profile(db, user)


@router.put("/profile", response_model=ProfileOut)
async def update_profile(
    body: ProfileUpdateRequest,
    user: CurrentUser,
    db: DbSession,
) -> ProfileOut:
    profile_text_changed = False

    if body.focus_profile is not None:
        cleaned = body.focus_profile.strip()
        if cleaned:
            if cleaned != user.focus_profile_tr:
                user.focus_profile_tr = cleaned
                user.profile_embedding = None
                profile_text_changed = True
            user.onboarded = True

    await db.commit()
    await db.refresh(user)

    settings = get_settings()
    if settings.enable_clustering and (
        profile_text_changed
        or (user.focus_profile_tr and user.profile_embedding is None)
    ):
        await _compute_and_save_user_embedding_bg(user.id)

    return await _serialize_profile(db, user)


@router.post("/pipeline/run", response_model=PipelineStatusResponse)
async def trigger_pipeline_run(
    background_tasks: BackgroundTasks,
    body: PipelineRunRequest | None = None,
) -> PipelineStatusResponse:
    max_synth = body.max_synthesize if body else None
    return await enqueue_or_run_pipeline(
        background_tasks, max_synthesize=max_synth, mode_label="manual"
    )


@router.get("/pipeline/status", response_model=PipelineStatusResponse)
async def get_pipeline_run_status() -> PipelineStatusResponse:
    return PipelineStatusResponse(**_local_pipeline_status)
