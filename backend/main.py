"""VERIS FastAPI uygulama giriş noktası."""

from __future__ import annotations

import asyncio
import logging
import uuid
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import SQLAlchemyError

from backend.api.admin import admin_router
from backend.api.routes import (
    is_pipeline_running,
    router as api_router,
    run_local_bg_pipeline,
)
from backend.config import get_settings
from backend.database import AsyncSessionLocal, init_db
from backend.seed import ensure_default_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("veris.api")

AUTO_PIPELINE_INTERVAL_SEC = 3600


async def _auto_pipeline_loop() -> None:
    """Sunucu açılışında ve saatte bir yeni haberleri arka planda işler."""
    settings = get_settings()
    mode = "startup"
    while True:
        try:
            if not is_pipeline_running():
                job_id = f"{mode}-{uuid.uuid4().hex[:8]}"
                await run_local_bg_pipeline(
                    job_id,
                    settings.pipeline_max_synthesize_per_run,
                    mode=mode,
                )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Otomatik pipeline döngüsünde hata oluştu")
        mode = "hourly"
        await asyncio.sleep(AUTO_PIPELINE_INTERVAL_SEC)


@asynccontextmanager
async def lifespan(app: FastAPI):
    bg_task: asyncio.Task[None] | None = None
    try:
        await init_db()
        async with AsyncSessionLocal() as session:
            _, created_sources = await ensure_default_seed(
                session, compute_embedding=False
            )
            logger.info(
                "VERIS API başlatıldı (yeni eklenen varsayılan kaynak: %s).",
                created_sources,
            )
        bg_task = asyncio.create_task(_auto_pipeline_loop())
    except (SQLAlchemyError, OSError) as e:
        logger.warning("Başlangıç seed kontrolü atlandı (DB hazır olmayabilir): %s", e)
    try:
        yield
    finally:
        if bg_task is not None:
            bg_task.cancel()
            with suppress(asyncio.CancelledError):
                await bg_task


settings = get_settings()

app = FastAPI(
    title="VERIS — Doğrulanmış Haber ve İlgi Akışı Sistemi",
    version="0.1.0",
    lifespan=lifespan,
)

cors_list = settings.cors_origin_list
allow_any_origin = "*" in cors_list

app.add_middleware(
    CORSMiddleware,
    allow_origins=[] if allow_any_origin else cors_list,
    allow_origin_regex=r"^https?://.*$" if allow_any_origin else None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router)
app.include_router(admin_router)


@app.get("/")
async def root():
    return {
        "service": "VERIS API",
        "docs": "/docs",
        "health": "/api/health",
    }
