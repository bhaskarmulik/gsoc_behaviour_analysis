from __future__ import annotations

from datetime import datetime

from fastapi import Depends, FastAPI, HTTPException, Query
from sqlalchemy.orm import Session

from gsoc_backend.api.dependencies import get_db_session, get_scoring_service
from gsoc_backend.config import get_settings
from gsoc_backend.database import get_engine, init_database
from gsoc_backend.nlp import get_nlp
from gsoc_backend.schemas import HealthResponse, PostIngestRequest, PostRecord, ScoreBreakdown, ScorePostsRequest, SimilarPostResult, TaskResponse
from gsoc_backend.services.persistence import get_post, list_posts, search_similar_posts
from gsoc_backend.services.scoring import RiskScoringService
from gsoc_backend.workers.tasks import ingest_reddit_task, score_posts_task


settings = get_settings()
app = FastAPI(title=settings.app_name)


@app.on_event("startup")
def startup() -> None:
    init_database()
    get_nlp()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        database=get_engine().dialect.name,
        redis=settings.redis_url,
        spacy_model="en_core_web_sm",
    )


@app.post("/ingest/reddit", response_model=TaskResponse)
def ingest_reddit(request: PostIngestRequest) -> TaskResponse:
    task = ingest_reddit_task.delay(request.model_dump())
    return TaskResponse(task_id=str(task.id), status="queued")


@app.post("/score/posts", response_model=TaskResponse)
def score_posts_endpoint(request: ScorePostsRequest) -> TaskResponse:
    task = score_posts_task.delay(request.model_dump())
    return TaskResponse(task_id=str(task.id), status="queued")


@app.get("/posts", response_model=list[PostRecord])
def get_posts(
    start_date: datetime | None = Query(default=None),
    end_date: datetime | None = Query(default=None),
    subreddit: str | None = Query(default=None),
    risk_classification: str | None = Query(default=None),
    session: Session = Depends(get_db_session),
) -> list[PostRecord]:
    return list_posts(session, start_date=start_date, end_date=end_date, subreddit=subreddit, risk_classification=risk_classification)


@app.get("/posts/{post_id}", response_model=ScoreBreakdown)
def get_post_details(post_id: int, session: Session = Depends(get_db_session)) -> ScoreBreakdown:
    post = get_post(session, post_id)
    if post is None or post.scored_post is None:
        raise HTTPException(status_code=404, detail="post not found")
    scored = post.scored_post
    return ScoreBreakdown(
        crisis_score=scored.crisis_score,
        temporal_score=scored.temporal_score,
        severity_score=scored.severity_score,
        inference_score=scored.inference_score,
        final_risk_score=scored.final_risk_score,
        risk_classification=scored.risk_classification,
        features=scored.feature_payload,
    )


@app.get("/search/similar", response_model=list[SimilarPostResult])
async def similar_posts(
    text: str,
    limit: int = Query(default=5, ge=1, le=20),
    session: Session = Depends(get_db_session),
    scoring_service: RiskScoringService = Depends(get_scoring_service),
) -> list[SimilarPostResult]:
    embedding = (await scoring_service.embedding_client.embed_texts([text]))[0]
    return search_similar_posts(session, query_embedding=embedding, limit=limit)

