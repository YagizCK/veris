"""
VERIS veri yapıları ve LLM çıktı şemaları (Pydantic v2).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from pydantic import BaseModel, Field, field_validator


@dataclass
class SourceSpec:
    name: str
    type: str  # "rss" | "hn_algolia"
    url: str
    source_id: int | None = None


@dataclass
class NewsItem:
    item_id: int
    source_name: str
    title: str
    url: str
    canonical_url: str
    summary_raw: str
    published_ts: float
    source_id: int | None = None
    full_text: str = ""
    fetch_status: str = "not_fetched"
    usable: bool = True
    entities: set[str] = field(default_factory=set)
    embedding: np.ndarray | None = None


@dataclass
class EventCluster:
    cluster_id: int
    items: list[NewsItem]
    centroid: np.ndarray
    entities: set[str]
    latest_ts: float
    relevance_score: float = 0.0
    final_rank_score: float = 0.0
    rank_debug: dict[str, Any] = field(default_factory=dict)


class ClaimItem(BaseModel):
    text: str = Field(
        description="Tek bir kaynaktaki tek bir somut olguya dayanan kısa Türkçe cümle (<=25 kelime)."
    )
    source_idx: int = Field(
        description="Bu iddianın dayandığı 0-tabanlı kaynak indeksi."
    )


class FactSynthesis(BaseModel):
    """Ortak katman (küme başına 1 kez üretilir ve DB'de önbelleklenir)."""

    headline: str = Field(
        description="Gürültüsüz, kaynakla birebir uyumlu net Türkçe başlık."
    )
    claims: list[ClaimItem] = Field(min_length=1, max_length=4)

    @field_validator("claims", mode="before")
    @classmethod
    def clamp_claims(cls, v: Any) -> Any:
        if isinstance(v, list) and len(v) > 4:
            return v[:4]
        return v


class RepairSynthesis(BaseModel):
    """Başarısız başlık veya iddialar için 1 tekrar haklı düzeltme şeması."""

    headline: str
    claims: list[ClaimItem] = Field(min_length=1, max_length=4)

    @field_validator("claims", mode="before")
    @classmethod
    def clamp_claims(cls, v: Any) -> Any:
        if isinstance(v, list) and len(v) > 4:
            return v[:4]
        return v


class DeepDiveSynthesis(BaseModel):
    """Kart açıldığında kaynak metinlere dayalı isteğe bağlı Analitik Derinleştirme."""

    technical_context: str = Field(
        description="Kaynak metinlere dayanan teknik bağlam ve arka plan (2-4 cümle)."
    )
    confirmed_details: list[str] = Field(
        default_factory=list,
        description="Kaynak metinlerde geçen ek somut teknik detaylar (en fazla 4 madde).",
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="Kaynaklarda henüz netleşmemiş veya belirtilmemiş noktalar (en fazla 3 madde).",
    )
    domain_takeaway: str = Field(
        description="Kullanıcının odak profili için abartısız, kaynak sınırları içinde teknik değerlendirme."
    )
