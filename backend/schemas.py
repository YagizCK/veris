"""FastAPI Pydantic v2 istek ve yanıt şemaları."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ClaimOut(BaseModel):
    id: int
    claim_text: str
    source_name: str
    source_url: str


class SourceItemOut(BaseModel):
    id: int
    source_name: str
    title: str
    url: str
    published_at: datetime


class FeedCardOut(BaseModel):
    cluster_id: int
    headline: str
    latest_at: datetime
    source_count: int
    claims: list[ClaimOut]
    sources: list[SourceItemOut]
    deep_dive_text: str | None = None
    is_liked: bool = False
    is_saved: bool = False


class FeedResponse(BaseModel):
    cards: list[FeedCardOut]
    focus_ratio: float
    total_unseen: int
    total_synthesized: int
    refill_triggered: bool = False
    pipeline_running: bool = False


class DeepDiveRequest(BaseModel):
    force: bool = False


class DeepDiveResponse(BaseModel):
    cluster_id: int
    deep_dive_text: str
    cached: bool


InteractionAction = Literal[
    "save",
    "like",
    "open_source",
    "long_read",
    "swipe_skip",
    "show_less",
    "unsave",
    "unlike",
]


class InteractionCreateRequest(BaseModel):
    cluster_id: int
    action: InteractionAction
    dwell_ms: int | None = Field(default=None, ge=0)


class InteractionResponse(BaseModel):
    id: int
    cluster_id: int
    action: str
    dwell_ms: int | None
    weight_applied: float
    profile_updated: bool
    created_at: datetime


class SavedResponse(BaseModel):
    query: str
    total: int
    cards: list[FeedCardOut]


class FeedbackReportRequest(BaseModel):
    claim_id: int | None = None
    reason: str = Field(min_length=3, max_length=1000)


class FeedbackReportResponse(BaseModel):
    id: int
    cluster_id: int
    claim_id: int | None
    reason: str
    trust_score_at_report: float | None
    created_at: datetime


class ProfileOut(BaseModel):
    user_id: int
    onboarded: bool
    focus_profile: str
    focus_ratio: float
    stats: dict[str, int] = Field(default_factory=dict)


class ProfileUpdateRequest(BaseModel):
    focus_profile: str | None = Field(default=None, min_length=3, max_length=2000)
    focus_ratio: float | None = Field(default=None, ge=0.5, le=1.0)


class AdminSourceOut(BaseModel):
    id: int
    name: str
    type: Literal["rss", "hn_algolia"]
    url: str
    is_active: bool
    created_at: datetime


class AdminSourceCreateRequest(BaseModel):
    name: str = Field(min_length=2, max_length=160)
    type: Literal["rss", "hn_algolia"] = "rss"
    url: str = Field(min_length=8, max_length=2000)
    is_active: bool = True


class AdminSourceUpdateRequest(BaseModel):
    is_active: bool


class AdminReportOut(BaseModel):
    id: int
    cluster_id: int
    headline: str
    claim_id: int | None
    reason: str
    trust_score_at_report: float | None
    created_at: datetime


class AdminClusterOut(BaseModel):
    id: int
    headline: str
    trust_score: float
    trust_badge: str
    support_ratio: str
    repair_applied: bool
    visible_in_feed: bool
    source_count: int
    latest_at: datetime


class AdminClaimDetailOut(BaseModel):
    id: int
    claim_text: str
    source_name: str
    source_url: str
    evidence_sentence: str
    entailment: float
    effective_contradiction: float
    unverified_numbers: list[str] = Field(default_factory=list)
    supported: bool


class AdminSourceItemOut(BaseModel):
    id: int
    source_name: str
    title: str
    url: str
    published_at: datetime
    fetch_status: str | None = None


class AdminClusterDetailResponse(BaseModel):
    id: int
    headline: str
    headline_verified: bool
    trust_score: float
    trust_badge: str
    support_ratio: str
    repair_applied: bool
    visible_in_feed: bool
    entities: list[str] = Field(default_factory=list)
    latest_at: datetime
    synthesized_at: datetime | None = None
    verification_meta: dict[str, Any] = Field(default_factory=dict)
    claims: list[AdminClaimDetailOut] = Field(default_factory=list)
    sources: list[AdminSourceItemOut] = Field(default_factory=list)


class AdminOverviewResponse(BaseModel):
    stats: dict[str, Any]
    pipeline_status: dict[str, Any]
    sources: list[AdminSourceOut]
    source_health: dict[str, dict[str, Any]] = Field(default_factory=dict)
    latest_eval: dict[str, Any] | None = None
    reports: list[AdminReportOut]
    recent_clusters: list[AdminClusterOut]


class PipelineRunRequest(BaseModel):
    max_synthesize: int | None = Field(default=None, ge=1, le=100)
    sync: bool = False


class PipelineStatusResponse(BaseModel):
    status: str
    job_id: str | None = None
    mode: str | None = None
    message: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
