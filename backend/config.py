"""Backend ortam konfigürasyonu (Pydantic Settings)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict

_ROOT_ENV = Path(__file__).resolve().parent.parent / ".env"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_ROOT_ENV),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "postgresql+asyncpg://veris:veris@localhost:5432/veris"
    redis_url: str = "redis://localhost:6379/0"

    llm_provider: str = "local"
    llm_base_url: str = "http://localhost:8080/v1"
    llm_api_key: str = "local-no-key"
    llm_model: str = "Qwen3.5-4B-Unsloth-UD-Q4_K_XL-Text-128K"
    disable_thinking: bool = True

    embedding_model: str = "BAAI/bge-m3"
    nli_model: str = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"

    enable_clustering: bool = True
    enable_verification: bool = True

    pipeline_max_synthesize_per_run: int = 50
    feed_auto_refill_threshold: int = 15
    min_feed_trust_score: float = 0.45
    admin_allowed_ips: str = "127.0.0.1,::1"
    cors_origins: str = "*"

    @property
    def cors_origin_list(self) -> List[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def admin_allowed_ip_set(self) -> set[str]:
        return {ip.strip() for ip in self.admin_allowed_ips.split(",") if ip.strip()}


@lru_cache
def get_settings() -> Settings:
    return Settings()
