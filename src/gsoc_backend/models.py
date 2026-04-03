from __future__ import annotations

from datetime import datetime

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from gsoc_backend.database import Base

try:
    from pgvector.sqlalchemy import Vector
except Exception:  # pragma: no cover
    Vector = None


def vector_column(dimensions: int = 1024):
    if Vector is not None:
        return mapped_column(Vector(dimensions), nullable=True)
    return mapped_column(JSON, nullable=True)


class RawPost(Base):
    __tablename__ = "raw_posts"
    __table_args__ = (UniqueConstraint("source", "source_post_id", name="uq_raw_post_source"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source: Mapped[str] = mapped_column(String(50), default="reddit")
    source_post_id: Mapped[str] = mapped_column(String(255), index=True)
    subreddit: Mapped[str] = mapped_column(String(255), index=True)
    title: Mapped[str] = mapped_column(Text)
    selftext: Mapped[str] = mapped_column(Text)
    url: Mapped[str] = mapped_column(Text)
    score: Mapped[int | None] = mapped_column(Integer, nullable=True)
    num_comments: Mapped[int | None] = mapped_column(Integer, nullable=True)
    num_upvotes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), index=True)
    scraped_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), default=datetime.utcnow)
    metadata_json: Mapped[dict] = mapped_column(JSON, default=dict)

    scored_post: Mapped["ScoredPost | None"] = relationship(back_populates="raw_post", uselist=False)


class ScoredPost(Base):
    __tablename__ = "scored_posts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    raw_post_id: Mapped[int] = mapped_column(ForeignKey("raw_posts.id"), unique=True, index=True)
    cleaned_title: Mapped[str] = mapped_column(Text)
    cleaned_selftext: Mapped[str] = mapped_column(Text)
    vader_title_sentiment: Mapped[float] = mapped_column(Float)
    vader_selftext_sentiment: Mapped[float] = mapped_column(Float)
    vader_sentiment: Mapped[str] = mapped_column(String(32))
    crisis_score: Mapped[float] = mapped_column(Float)
    temporal_score: Mapped[float] = mapped_column(Float)
    severity_score: Mapped[float] = mapped_column(Float)
    inference_score: Mapped[float] = mapped_column(Float)
    final_risk_score: Mapped[float] = mapped_column(Float, index=True)
    risk_classification: Mapped[str] = mapped_column(String(32), index=True)
    scoring_version: Mapped[str] = mapped_column(String(32), index=True)
    feature_payload: Mapped[dict] = mapped_column(JSON, default=dict)
    geospatial_payload: Mapped[dict] = mapped_column(JSON, default=dict)
    embedding = vector_column()
    scored_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), default=datetime.utcnow)

    raw_post: Mapped[RawPost] = relationship(back_populates="scored_post")


class ScoringRunAudit(Base):
    __tablename__ = "scoring_run_audit"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    scoring_version: Mapped[str] = mapped_column(String(32), index=True)
    threshold_high: Mapped[float] = mapped_column(Float)
    threshold_low: Mapped[float] = mapped_column(Float)
    embedding_model: Mapped[str] = mapped_column(String(128))
    embedding_provider: Mapped[str] = mapped_column(String(64), default="jina")
    run_metadata: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), default=datetime.utcnow)

