from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class PostIngestRequest(BaseModel):
    subreddits: list[str] | None = None
    limit: int = Field(default=100, ge=1, le=500)


class ScorePostsRequest(BaseModel):
    post_ids: list[int] | None = None
    only_unprocessed: bool = True


class RiskClassification(BaseModel):
    label: str
    score: float


class ScoreBreakdown(BaseModel):
    crisis_score: float
    temporal_score: float
    severity_score: float
    inference_score: float
    final_risk_score: float
    risk_classification: str
    features: dict


class PostRecord(BaseModel):
    id: int
    source_post_id: str
    subreddit: str
    title: str
    selftext: str
    url: str
    created_at: datetime
    risk_classification: str | None = None
    final_risk_score: float | None = None

    model_config = {"from_attributes": True}


class SimilarPostResult(BaseModel):
    raw_post_id: int
    source_post_id: str
    title: str
    subreddit: str
    similarity: float
    risk_classification: str | None = None


class TaskResponse(BaseModel):
    task_id: str
    status: str


class HealthResponse(BaseModel):
    status: str
    database: str
    redis: str
    spacy_model: str

