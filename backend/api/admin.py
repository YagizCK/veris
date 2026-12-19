"""
Yalnızca sunucu IP'sinden (Docker host / localhost / ADMIN_ALLOWED_IPS) erişilebilen
basit VERIS Yönetici API uçları (`/api/admin/*`).
"""

from __future__ import annotations

import ipaddress
import logging
from typing import Any, Dict, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Request
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from backend.api.routes import (
    _local_pipeline_status,
    enqueue_or_run_pipeline,
    get_redis_pool,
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
from backend.rate_limit import get_client_ip
from backend.schemas import (
    AdminClusterOut,
    AdminOverviewResponse,
    AdminReportOut,
    AdminSourceCreateRequest,
    AdminSourceOut,
    AdminSourceUpdateRequest,
    PipelineRunRequest,
    PipelineStatusResponse,
)
from backend.services.feed_service import is_cluster_trust_eligible
from backend.worker import get_pipeline_status

admin_router = APIRouter(prefix="/api/admin", tags=["admin"])
logger = logging.getLogger("veris.admin")


def _normalize_ip(raw: str) -> str:
    ip_str = (raw or "").strip()
    if not ip_str:
        return ""
    try:
        addr = ipaddress.ip_address(ip_str)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            return str(addr.ipv4_mapped)
        return str(addr)
    except ValueError:
        return ip_str


def _is_docker_local_bridge_ip(ip_str: str) -> bool:
    """Loopback veya yerel Docker/WSL2 köprü ağı IP'si."""
    try:
        addr = ipaddress.ip_address(_normalize_ip(ip_str))
        return addr.is_loopback or addr.is_private
    except ValueError:
        return False


def _strip_host_port(host_header: str) -> str:
    h = (host_header or "").strip().lower()
    if h.startswith("["):
        end = h.find("]")
        return h[1:end] if end != -1 else h
    return h.split(":")[0]


async def require_server_ip(request: Request) -> None:
    """
    Yalnızca Docker'ın çalıştığı sunucudan (localhost / 127.0.0.1 / ::1 veya
    .env'deki ADMIN_ALLOWED_IPS) gelen isteklere izin verir.
    """
    settings = get_settings()
    allowed_ips = {_normalize_ip(ip) for ip in settings.admin_allowed_ip_set} | {
        "127.0.0.1",
        "::1",
    }

    client_ip = _normalize_ip(get_client_ip(request))
    peer_ip = _normalize_ip(request.client.host if request.client else "")
    orig_host = _strip_host_port(
        request.headers.get("x-original-host")
        or request.headers.get("host")
        or ""
    )

    # 1. İstemci IP'si doğrudan izinli listedeyse (127.0.0.1, ::1 veya ADMIN_ALLOWED_IPS)
    if client_ip in allowed_ips:
        return

    # 2. Docker Desktop Windows/Mac veya Docker bridge üzerinden sunucudaki localhost'tan açıldıysa
    # (Caddy dışarıdan istek yönlendirirken gerçek dış IP'yi X-Forwarded-For'a yazar ve Host dış alan adıdır)
    if _is_docker_local_bridge_ip(client_ip) and (
        orig_host in ("localhost", "127.0.0.1", "::1") or orig_host in allowed_ips
    ):
        return

    logger.warning(
        "Admin erişimi reddedildi: client_ip=%s peer_ip=%s orig_host=%s xff=%s",
        client_ip,
        peer_ip,
        orig_host,
        request.headers.get("x-forwarded-for", ""),
    )
    raise HTTPException(
        status_code=403,
        detail="Yönetici paneline yalnızca sunucu üzerinden erişilebilir.",
    )


@admin_router.get(
    "/overview",
    response_model=AdminOverviewResponse,
    dependencies=[Depends(require_server_ip)],
)
async def admin_overview(db: AsyncSession = Depends(get_db)) -> AdminOverviewResponse:
    raw_items_count = (await db.execute(select(func.count(RawItemModel.id)))).scalar_one()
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
        await db.execute(
            select(EventClusterModel)
            .where(EventClusterModel.headline.is_not(None))
            .options(selectinload(EventClusterModel.raw_items))
            .order_by(EventClusterModel.latest_at.desc())
            .limit(100)
        )
    ).scalars().all()

    visible_count = sum(1 for c in synth_clusters if is_cluster_trust_eligible(c))
    hidden_low_trust = len(synth_clusters) - visible_count

    sources = (
        await db.execute(select(SourceModel).order_by(SourceModel.id.asc()))
    ).scalars().all()

    reports = (
        await db.execute(
            select(FeedbackReportModel)
            .options(selectinload(FeedbackReportModel.cluster))
            .order_by(FeedbackReportModel.created_at.desc())
            .limit(50)
        )
    ).scalars().all()

    redis = await get_redis_pool()
    try:
        p_status = await get_pipeline_status(redis) if redis else _local_pipeline_status
    finally:
        if redis is not None:
            await redis.aclose()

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
        reports=[
            AdminReportOut(
                id=r.id,
                cluster_id=r.cluster_id,
                headline=(r.cluster.headline if r.cluster and r.cluster.headline else f"#{r.cluster_id}"),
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


@admin_router.post(
    "/pipeline/run",
    response_model=PipelineStatusResponse,
    dependencies=[Depends(require_server_ip)],
)
async def admin_trigger_pipeline(
    background_tasks: BackgroundTasks,
    body: Optional[PipelineRunRequest] = None,
) -> PipelineStatusResponse:
    max_synth = body.max_synthesize if body else None
    return await enqueue_or_run_pipeline(
        background_tasks, max_synthesize=max_synth, mode_label="admin"
    )


@admin_router.post(
    "/sources",
    response_model=AdminSourceOut,
    dependencies=[Depends(require_server_ip)],
)
async def admin_create_source(
    body: AdminSourceCreateRequest,
    db: AsyncSession = Depends(get_db),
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


@admin_router.patch(
    "/sources/{source_id}",
    response_model=AdminSourceOut,
    dependencies=[Depends(require_server_ip)],
)
async def admin_toggle_source(
    source_id: int,
    body: AdminSourceUpdateRequest,
    db: AsyncSession = Depends(get_db),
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


@admin_router.delete(
    "/sources/{source_id}",
    dependencies=[Depends(require_server_ip)],
)
async def admin_delete_source(
    source_id: int,
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    src = (
        await db.execute(select(SourceModel).where(SourceModel.id == source_id))
    ).scalar_one_or_none()
    if src is None:
        raise HTTPException(status_code=404, detail="Kaynak bulunamadı.")
    await db.delete(src)
    await db.commit()
    return {"deleted": True, "source_id": source_id}


@admin_router.delete(
    "/reports/{report_id}",
    dependencies=[Depends(require_server_ip)],
)
async def admin_resolve_report(
    report_id: int,
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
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


@admin_router.delete(
    "/clusters/{cluster_id}",
    dependencies=[Depends(require_server_ip)],
)
async def admin_delete_cluster(
    cluster_id: int,
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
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
