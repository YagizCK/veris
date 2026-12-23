"""
Redis + ARQ Arka Plan İşçisi:
- Periyodik kaynak tarama + artımlı kümeleme + ortak olgu sentezi + NLI doğrulama (cron)
- API üzerinden tek tıkla tetiklenen anlık `run_pipeline_job` işi
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from typing import Any, ClassVar

from arq import cron
from arq.connections import RedisSettings
from redis.exceptions import RedisError
from sqlalchemy import func, select

from backend.config import get_settings
from backend.database import AsyncSessionLocal
from backend.models import EventClusterModel
from backend.seed import ensure_default_seed
from backend.services.pipeline_runner import run_incremental_pipeline

logger = logging.getLogger("veris.worker")

PIPELINE_STATUS_KEY = "veris:pipeline:status"
PIPELINE_LOCK_KEY = "veris:pipeline:running"


async def set_pipeline_status(redis: Any, payload: dict[str, Any]) -> None:
    if redis is None:
        return
    try:
        await redis.set(
            PIPELINE_STATUS_KEY,
            json.dumps(payload, ensure_ascii=False),
            ex=86400,
        )
    except (RedisError, OSError, TypeError) as e:
        logger.warning("Redis pipeline durumu yazılamadı: %s", e)


async def get_pipeline_status(redis: Any) -> dict[str, Any]:
    if redis is None:
        return {"status": "idle"}
    try:
        raw = await redis.get(PIPELINE_STATUS_KEY)
        if raw:
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            return json.loads(raw)
    except (RedisError, OSError, ValueError) as e:
        logger.warning("Redis pipeline durumu okunamadı: %s", e)
    return {"status": "idle"}


async def _execute_pipeline_with_status(
    redis: Any,
    job_id: str | None,
    mode: str,
    max_synthesize: int | None = None,
) -> dict[str, Any]:
    started_at = datetime.now(UTC).isoformat()
    base_state: dict[str, Any] = {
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

    async def on_progress(info: dict[str, Any]) -> None:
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
            "finished_at": datetime.now(UTC).isoformat(),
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
        logger.exception("Pipeline görevi hata verdi")
        fail_state = {
            **base_state,
            "status": "failed",
            "finished_at": datetime.now(UTC).isoformat(),
            "message": "Güncelleme sırasında bir sorun oluştu.",
            "error": str(e),
        }
        await set_pipeline_status(redis, fail_state)
        raise


async def run_pipeline_job(
    ctx: dict[str, Any], max_synthesize: int | None = None
) -> dict[str, Any]:
    redis = ctx.get("redis")
    job_id = ctx.get("job_id")
    return await _execute_pipeline_with_status(
        redis=redis, job_id=job_id, mode="arq", max_synthesize=max_synthesize
    )


async def scheduled_pipeline_run(ctx: dict[str, Any]) -> dict[str, Any]:
    redis = ctx.get("redis")
    current = await get_pipeline_status(redis)
    if current.get("status") in ("running", "queued"):
        logger.info("Boru hattı zaten çalışıyor; zamanlanmış tetikleme atlandı.")
        return {"skipped": True, "reason": "already_running"}
    job_id = ctx.get("job_id") or "cron"
    return await _execute_pipeline_with_status(
        redis=redis, job_id=job_id, mode="cron", max_synthesize=None
    )


async def startup(ctx: dict[str, Any]) -> None:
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


async def shutdown(ctx: dict[str, Any]) -> None:
    logger.info("VERIS ARQ worker kapatılıyor.")


settings = get_settings()


class WorkerSettings:
    functions: ClassVar[list[Any]] = [run_pipeline_job]
    cron_jobs: ClassVar[list[Any]] = [
        cron(scheduled_pipeline_run, minute={0, 15, 30, 45}, timeout=3600, unique=True),
    ]
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    on_startup = startup
    on_shutdown = shutdown
    job_timeout = 3600
    max_jobs = 1
    keep_result = 3600
