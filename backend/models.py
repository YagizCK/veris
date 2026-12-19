"""
VERIS PostgreSQL + pgvector (HNSW) + Full-Text Search (tsvector GIN) ORM modelleri.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base
from pipeline.config import EMBEDDING_DIM, FOCUS_RATIO


class SourceModel(Base):
    __tablename__ = "sources"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    type: Mapped[str] = mapped_column(String(32), nullable=False)  # rss | hn_algolia
    url: Mapped[str] = mapped_column(Text, nullable=False, unique=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    raw_items: Mapped[List["RawItemModel"]] = relationship(
        back_populates="source", cascade="all, delete-orphan"
    )


class EventClusterModel(Base):
    __tablename__ = "event_clusters"
    __table_args__ = (
        Index(
            "ix_event_clusters_centroid_hnsw",
            "centroid",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"centroid": "vector_cosine_ops"},
        ),
        Index(
            "ix_event_clusters_fts_vector",
            "fts_vector",
            postgresql_using="gin",
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    centroid: Mapped[Any] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    entities: Mapped[List[str]] = mapped_column(JSONB, nullable=False, default=list)
    latest_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )

    # Ortak sentez katmanı (küme başına 1 kez DB'de önbelleklenir)
    headline: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    headline_verified: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    trust_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    trust_badge: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    support_ratio: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    repair_applied: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    verification_meta: Mapped[Optional[Dict[str, Any]]] = mapped_column(
        JSONB, nullable=True
    )
    fts_vector: Mapped[Optional[Any]] = mapped_column(TSVECTOR, nullable=True)

    synthesized_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    raw_items: Mapped[List["RawItemModel"]] = relationship(
        back_populates="cluster",
        order_by="RawItemModel.published_at.desc()",
    )
    claims: Mapped[List["ClusterClaimModel"]] = relationship(
        back_populates="cluster",
        cascade="all, delete-orphan",
        order_by="ClusterClaimModel.position.asc()",
    )
    implications: Mapped[List["UserImplicationModel"]] = relationship(
        back_populates="cluster", cascade="all, delete-orphan"
    )
    interactions: Mapped[List["UserInteractionModel"]] = relationship(
        back_populates="cluster", cascade="all, delete-orphan"
    )
    feedback_reports: Mapped[List["FeedbackReportModel"]] = relationship(
        back_populates="cluster", cascade="all, delete-orphan"
    )


class RawItemModel(Base):
    __tablename__ = "raw_items"
    __table_args__ = (
        Index(
            "ix_raw_items_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sources.id", ondelete="CASCADE"), nullable=False, index=True
    )
    cluster_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("event_clusters.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    title: Mapped[str] = mapped_column(Text, nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    canonical_url: Mapped[str] = mapped_column(
        Text, nullable=False, unique=True, index=True
    )
    summary_raw: Mapped[str] = mapped_column(Text, nullable=False, default="")
    full_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    fetch_status: Mapped[str] = mapped_column(
        String(64), nullable=False, default="not_fetched"
    )
    published_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )
    entities: Mapped[List[str]] = mapped_column(JSONB, nullable=False, default=list)
    embedding: Mapped[Optional[Any]] = mapped_column(
        Vector(EMBEDDING_DIM), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    source: Mapped["SourceModel"] = relationship(back_populates="raw_items")
    cluster: Mapped[Optional["EventClusterModel"]] = relationship(
        back_populates="raw_items"
    )


class ClusterClaimModel(Base):
    __tablename__ = "cluster_claims"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cluster_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("event_clusters.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    claim_text: Mapped[str] = mapped_column(Text, nullable=False)
    source_name: Mapped[str] = mapped_column(String(160), nullable=False)
    source_url: Mapped[str] = mapped_column(Text, nullable=False, default="")
    evidence_sentence: Mapped[str] = mapped_column(Text, nullable=False, default="")
    entailment: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    effective_contradiction: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0
    )
    unverified_numbers: Mapped[List[str]] = mapped_column(
        JSONB, nullable=False, default=list
    )
    supported: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    cluster: Mapped["EventClusterModel"] = relationship(back_populates="claims")


class UserModel(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    device_id: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, unique=True, index=True
    )
    onboarded: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False
    )
    focus_profile_tr: Mapped[str] = mapped_column(Text, nullable=False, default="")
    focus_profile_en: Mapped[str] = mapped_column(Text, nullable=False, default="")
    profile_embedding: Mapped[Optional[Any]] = mapped_column(
        Vector(EMBEDDING_DIM), nullable=True
    )
    focus_ratio: Mapped[float] = mapped_column(
        Float, nullable=False, default=FOCUS_RATIO
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
        onupdate=func.now(),
    )

    interactions: Mapped[List["UserInteractionModel"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    implications: Mapped[List["UserImplicationModel"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    feedback_reports: Mapped[List["FeedbackReportModel"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class UserInteractionModel(Base):
    __tablename__ = "user_interactions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    cluster_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("event_clusters.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    action: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    dwell_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), index=True
    )

    user: Mapped["UserModel"] = relationship(back_populates="interactions")
    cluster: Mapped["EventClusterModel"] = relationship(back_populates="interactions")


class UserImplicationModel(Base):
    __tablename__ = "user_implications"
    __table_args__ = (
        UniqueConstraint("user_id", "cluster_id", name="uq_user_implications_user_cluster"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    cluster_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("event_clusters.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    practical_implication: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    deep_dive_text: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    user: Mapped["UserModel"] = relationship(back_populates="implications")
    cluster: Mapped["EventClusterModel"] = relationship(back_populates="implications")


class FeedbackReportModel(Base):
    __tablename__ = "feedback_reports"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    cluster_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("event_clusters.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    claim_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey("cluster_claims.id", ondelete="SET NULL"),
        nullable=True,
    )
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    trust_score_at_report: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    user: Mapped["UserModel"] = relationship(back_populates="feedback_reports")
    cluster: Mapped["EventClusterModel"] = relationship(
        back_populates="feedback_reports"
    )
