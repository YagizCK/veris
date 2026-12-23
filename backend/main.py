"""VERIS FastAPI uygulama giriş noktası."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.exc import SQLAlchemyError

from backend.api.admin import admin_router
from backend.api.routes import router as api_router
from backend.config import get_settings
from backend.database import AsyncSessionLocal
from backend.seed import ensure_default_seed

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("veris.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        async with AsyncSessionLocal() as session:
            _, created_sources = await ensure_default_seed(
                session, compute_embedding=False
            )
            logger.info(
                "VERIS API başlatıldı (yeni eklenen varsayılan kaynak: %s).",
                created_sources,
            )
    except (SQLAlchemyError, OSError) as e:
        logger.warning("Başlangıç seed kontrolü atlandı (DB hazır olmayabilir): %s", e)
    yield


settings = get_settings()

app = FastAPI(
    title="VERIS — Verified Event & Relevance Intelligence System",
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
