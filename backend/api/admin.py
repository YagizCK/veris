"""VERIS Yönetici API uçları (`/api/admin/*`)."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.api.routes import (
    enqueue_or_run_pipeline,
    get_local_pipeline_status,
)
from backend.config import get_settings
from backend.database import get_db
from backend.models import (
    EventClusterModel,
    FeedbackReportModel,
    RawItemModel,
    SourceModel,
    UserInteractionModel,
    UserModel,
)
from backend.schemas import (
    AdminClaimDetailOut,
    AdminClusterDetailResponse,
    AdminClusterOut,
    AdminOverviewResponse,
    AdminReportOut,
    AdminSourceCreateRequest,
    AdminSourceItemOut,
    AdminSourceOut,
    AdminSourceUpdateRequest,
    PipelineRunRequest,
    PipelineStatusResponse,
)
from backend.services.feed_service import is_cluster_trust_eligible
from backend.services.pipeline_runner import get_source_health

DbSession = Annotated[AsyncSession, Depends(get_db)]

admin_router = APIRouter(prefix="/api/admin", tags=["admin"])


@admin_router.get("/overview", response_model=AdminOverviewResponse)
async def admin_overview(db: DbSession) -> AdminOverviewResponse:
    raw_items_count = (
        await db.execute(select(func.count(RawItemModel.id)))
    ).scalar_one()
    clusters_count = (
        await db.execute(select(func.count(EventClusterModel.id)))
    ).scalar_one()
    users_count = (await db.execute(select(func.count(UserModel.id)))).scalar_one()
    devices_count = (
        await db.execute(
            select(func.count(UserModel.id)).where(UserModel.device_id.is_not(None))
        )
    ).scalar_one()
    interactions_count = (
        await db.execute(select(func.count(UserInteractionModel.id)))
    ).scalar_one()

    synth_clusters = (
        (
            await db.execute(
                select(EventClusterModel)
                .where(EventClusterModel.headline.is_not(None))
                .options(selectinload(EventClusterModel.raw_items))
                .order_by(EventClusterModel.latest_at.desc())
                .limit(100)
            )
        )
        .scalars()
        .all()
    )

    visible_count = sum(1 for c in synth_clusters if is_cluster_trust_eligible(c))
    hidden_low_trust = len(synth_clusters) - visible_count

    sources = (
        (await db.execute(select(SourceModel).order_by(SourceModel.id.asc())))
        .scalars()
        .all()
    )

    reports = (
        (
            await db.execute(
                select(FeedbackReportModel)
                .options(selectinload(FeedbackReportModel.cluster))
                .order_by(FeedbackReportModel.created_at.desc())
                .limit(50)
            )
        )
        .scalars()
        .all()
    )

    source_health = get_source_health()
    p_status = get_local_pipeline_status()

    settings = get_settings()

    return AdminOverviewResponse(
        stats={
            "raw_items": int(raw_items_count),
            "event_clusters": int(clusters_count),
            "visible_cards": int(visible_count),
            "hidden_low_trust_cards": int(hidden_low_trust),
            "total_users": int(users_count),
            "active_devices": int(devices_count),
            "interactions": int(interactions_count),
            "open_reports": len(reports),
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model,
            "min_feed_trust_score": settings.min_feed_trust_score,
            "enable_clustering": settings.enable_clustering,
            "enable_verification": settings.enable_verification,
        },
        pipeline_status=p_status,
        sources=[
            AdminSourceOut(
                id=s.id,
                name=s.name,
                type="hn_algolia" if s.type == "hn_algolia" else "rss",
                url=s.url,
                is_active=bool(s.is_active),
                created_at=s.created_at,
            )
            for s in sources
        ],
        source_health=source_health,
        reports=[
            AdminReportOut(
                id=r.id,
                cluster_id=r.cluster_id,
                headline=(
                    r.cluster.headline
                    if r.cluster and r.cluster.headline
                    else f"#{r.cluster_id}"
                ),
                claim_id=r.claim_id,
                reason=r.reason,
                trust_score_at_report=r.trust_score_at_report,
                created_at=r.created_at,
            )
            for r in reports
        ],
        recent_clusters=[
            AdminClusterOut(
                id=c.id,
                headline=c.headline or "",
                trust_score=round(float(c.trust_score or 0.0), 3),
                trust_badge=c.trust_badge or "",
                support_ratio=c.support_ratio or "",
                repair_applied=bool(c.repair_applied),
                visible_in_feed=is_cluster_trust_eligible(c),
                source_count=len(c.raw_items),
                latest_at=c.latest_at,
            )
            for c in synth_clusters[:40]
        ],
    )


@admin_router.post("/pipeline/run", response_model=PipelineStatusResponse)
async def admin_trigger_pipeline(
    background_tasks: BackgroundTasks,
    body: PipelineRunRequest | None = None,
) -> PipelineStatusResponse:
    max_synth = body.max_synthesize if body else None
    return await enqueue_or_run_pipeline(
        background_tasks, max_synthesize=max_synth, mode_label="admin"
    )


@admin_router.post("/sources", response_model=AdminSourceOut)
async def admin_create_source(
    body: AdminSourceCreateRequest,
    db: DbSession,
) -> AdminSourceOut:
    clean_url = body.url.strip()
    existing = (
        await db.execute(select(SourceModel).where(SourceModel.url == clean_url))
    ).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(status_code=409, detail="Bu kaynak zaten kayıtlı.")

    src = SourceModel(
        name=body.name.strip(),
        type=body.type,
        url=clean_url,
        is_active=body.is_active,
    )
    db.add(src)
    await db.commit()
    await db.refresh(src)
    return AdminSourceOut(
        id=src.id,
        name=src.name,
        type="hn_algolia" if src.type == "hn_algolia" else "rss",
        url=src.url,
        is_active=bool(src.is_active),
        created_at=src.created_at,
    )


@admin_router.patch("/sources/{source_id}", response_model=AdminSourceOut)
async def admin_toggle_source(
    source_id: int,
    body: AdminSourceUpdateRequest,
    db: DbSession,
) -> AdminSourceOut:
    src = (
        await db.execute(select(SourceModel).where(SourceModel.id == source_id))
    ).scalar_one_or_none()
    if src is None:
        raise HTTPException(status_code=404, detail="Kaynak bulunamadı.")
    src.is_active = body.is_active
    await db.commit()
    await db.refresh(src)
    return AdminSourceOut(
        id=src.id,
        name=src.name,
        type="hn_algolia" if src.type == "hn_algolia" else "rss",
        url=src.url,
        is_active=bool(src.is_active),
        created_at=src.created_at,
    )


@admin_router.delete("/sources/{source_id}")
async def admin_delete_source(
    source_id: int,
    db: DbSession,
) -> dict[str, Any]:
    src = (
        await db.execute(select(SourceModel).where(SourceModel.id == source_id))
    ).scalar_one_or_none()
    if src is None:
        raise HTTPException(status_code=404, detail="Kaynak bulunamadı.")
    await db.delete(src)
    await db.commit()
    return {"deleted": True, "source_id": source_id}


@admin_router.delete("/reports/{report_id}")
async def admin_resolve_report(
    report_id: int,
    db: DbSession,
) -> dict[str, Any]:
    rep = (
        await db.execute(
            select(FeedbackReportModel).where(FeedbackReportModel.id == report_id)
        )
    ).scalar_one_or_none()
    if rep is None:
        raise HTTPException(status_code=404, detail="Rapor bulunamadı.")
    await db.delete(rep)
    await db.commit()
    return {"resolved": True, "report_id": report_id}


@admin_router.get("/clusters/{cluster_id}", response_model=AdminClusterDetailResponse)
async def admin_cluster_detail(
    cluster_id: int,
    db: DbSession,
) -> AdminClusterDetailResponse:
    cl = (
        await db.execute(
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
    if cl is None:
        raise HTTPException(status_code=404, detail="Kart bulunamadı.")

    claims_out = [
        AdminClaimDetailOut(
            id=c.id,
            claim_text=c.claim_text,
            source_name=c.source_name,
            source_url=c.source_url or "",
            evidence_sentence=c.evidence_sentence or "",
            entailment=round(float(c.entailment or 0.0), 4),
            effective_contradiction=round(float(c.effective_contradiction or 0.0), 4),
            unverified_numbers=list(c.unverified_numbers or []),
            supported=bool(c.supported),
        )
        for c in sorted(cl.claims, key=lambda x: x.position)
    ]
    sources_out = [
        AdminSourceItemOut(
            id=ri.id,
            source_name=ri.source.name if ri.source else "Kaynak",
            title=ri.title,
            url=ri.url,
            published_at=ri.published_at,
            fetch_status=ri.fetch_status,
        )
        for ri in sorted(cl.raw_items, key=lambda x: x.published_at, reverse=True)
    ]

    return AdminClusterDetailResponse(
        id=cl.id,
        headline=cl.headline or "",
        headline_verified=bool(cl.headline_verified),
        trust_score=round(float(cl.trust_score or 0.0), 3),
        trust_badge=cl.trust_badge or "",
        support_ratio=cl.support_ratio or "",
        repair_applied=bool(cl.repair_applied),
        visible_in_feed=is_cluster_trust_eligible(cl),
        entities=list(cl.entities or []),
        latest_at=cl.latest_at,
        synthesized_at=cl.synthesized_at,
        verification_meta=dict(cl.verification_meta or {}),
        claims=claims_out,
        sources=sources_out,
    )


@admin_router.delete("/clusters/{cluster_id}")
async def admin_delete_cluster(
    cluster_id: int,
    db: DbSession,
) -> dict[str, Any]:
    cl = (
        await db.execute(
            select(EventClusterModel).where(EventClusterModel.id == cluster_id)
        )
    ).scalar_one_or_none()
    if cl is None:
        raise HTTPException(status_code=404, detail="Kart bulunamadı.")
    await db.delete(cl)
    await db.commit()
    return {"deleted": True, "cluster_id": cluster_id}
