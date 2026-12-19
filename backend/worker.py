"""
Redis + ARQ Arka Plan İşçisi:
- Periyodik kaynak tarama + artımlı kümeleme + ortak olgu sentezi + NLI doğrulama (cron)
- API üzerinden tek tıkla tetiklenen anlık `run_pipeline_job` işi
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from arq import cron
from arq.connections import RedisSettings
from sqlalchemy import func, select

from backend.config import get_settings
from backend.database import AsyncSessionLocal
from backend.models import EventClusterModel
from backend.seed import ensure_default_seed
from backend.services.pipeline_runner import run_incremental_pipeline

logger = logging.getLogger("veris.worker")

PIPELINE_STATUS_KEY = "veris:pipeline:status"
PIPELINE_LOCK_KEY = "veris:pipeline:running"


async def set_pipeline_status(redis: Any, payload: Dict[str, Any]) -> None:
    if redis is None:
        return
    try:
        await redis.set(
            PIPELINE_STATUS_KEY,
            json.dumps(payload, ensure_ascii=False),
            ex=86400,
        )
    except Exception as e:
        logger.warning("Redis pipeline durumu yazılamadı: %s", e)


async def get_pipeline_status(redis: Any) -> Dict[str, Any]:
    if redis is None:
        return {"status": "idle"}
    try:
        raw = await redis.get(PIPELINE_STATUS_KEY)
        if raw:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            return json.loads(raw)
    except Exception as e:
        logger.warning("Redis pipeline durumu okunamadı: %s", e)
    return {"status": "idle"}


async def _execute_pipeline_with_status(
    redis: Any,
    job_id: Optional[str],
    mode: str,
    max_synthesize: Optional[int] = None,
) -> Dict[str, Any]:
    started_at = datetime.now(timezone.utc).isoformat()
    base_state: Dict[str, Any] = {
        "status": "running",
        "job_id": job_id,
        "mode": mode,
        "started_at": started_at,
        "finished_at": None,
        "message": "Güncelleme başlatıldı...",
        "result": None,
        "error": None,
    }
    await set_pipeline_status(redis, base_state)

    async def on_progress(info: Dict[str, Any]) -> None:
        state = {
            **base_state,
            "status": "running",
            "message": info.get("message", base_state["message"]),
        }
        await set_pipeline_status(redis, state)

    try:
        result = await run_incremental_pipeline(
            max_synthesize=max_synthesize, progress_cb=on_progress
        )
        done_state = {
            **base_state,
            "status": "completed",
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "message": (
                f"{result['synthesized_cards_this_run']} yeni haber eklendi."
                if result["synthesized_cards_this_run"] > 0
                else "Akış güncel."
            ),
            "result": result,
        }
        await set_pipeline_status(redis, done_state)
        return result
    except Exception as e:
        logger.exception("Pipeline görevi hata verdi: %s", e)
        fail_state = {
            **base_state,
            "status": "failed",
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "message": "Güncelleme sırasında bir sorun oluştu.",
            "error": str(e),
        }
        await set_pipeline_status(redis, fail_state)
        raise


async def run_pipeline_job(
    ctx: Dict[str, Any], max_synthesize: Optional[int] = None
) -> Dict[str, Any]:
    redis = ctx.get("redis")
    job_id = ctx.get("job_id")
    return await _execute_pipeline_with_status(
        redis=redis, job_id=job_id, mode="arq", max_synthesize=max_synthesize
    )


async def scheduled_pipeline_run(ctx: Dict[str, Any]) -> Dict[str, Any]:
    redis = ctx.get("redis")
    current = await get_pipeline_status(redis)
    if current.get("status") in ("running", "queued"):
        logger.info("Boru hattı zaten çalışıyor; zamanlanmış tetikleme atlandı.")
        return {"skipped": True, "reason": "already_running"}
    job_id = ctx.get("job_id") or "cron"
    return await _execute_pipeline_with_status(
        redis=redis, job_id=job_id, mode="cron", max_synthesize=None
    )


async def startup(ctx: Dict[str, Any]) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    async with AsyncSessionLocal() as session:
        await ensure_default_seed(session, compute_embedding=False)
        synthesized_count = (
            await session.execute(
                select(func.count(EventClusterModel.id)).where(
                    EventClusterModel.headline.is_not(None)
                )
            )
        ).scalar_one()

    redis = ctx.get("redis")
    if redis is not None and synthesized_count < settings.pipeline_max_synthesize_per_run:
        current = await get_pipeline_status(redis)
        if current.get("status") not in ("running", "queued"):
            job = await redis.enqueue_job(
                "run_pipeline_job",
                max_synthesize=settings.pipeline_max_synthesize_per_run,
            )
            await set_pipeline_status(
                redis,
                {
                    "status": "queued",
                    "job_id": job.job_id if job else "startup",
                    "mode": "startup",
                    "message": "Haberler hazırlanıyor...",
                },
            )
            logger.info(
                "Başlangıçta %s kart bulundu (< %s); otomatik 50'lik paket kuyruğa alındı.",
                synthesized_count,
                settings.pipeline_max_synthesize_per_run,
            )

    logger.info("VERIS ARQ worker hazır.")


async def shutdown(ctx: Dict[str, Any]) -> None:
    logger.info("VERIS ARQ worker kapatılıyor.")


settings = get_settings()


class WorkerSettings:
    functions = [run_pipeline_job]
    cron_jobs = [
        cron(scheduled_pipeline_run, minute={0, 15, 30, 45}, timeout=3600, unique=True),
    ]
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    on_startup = startup
    on_shutdown = shutdown
    job_timeout = 3600
    max_jobs = 1
    keep_result = 3600
