from __future__ import annotations

from dataclasses import asdict
from math import sqrt
from typing import Iterable

from sqlalchemy import Select, select
from sqlalchemy.orm import Session, joinedload

from gsoc_backend.models import RawPost, ScoredPost, ScoringRunAudit
from gsoc_backend.schemas import PostRecord, SimilarPostResult
from gsoc_backend.services.scraper import ScrapedPost
from gsoc_backend.services.scoring import RiskScoringService


def upsert_raw_posts(session: Session, posts: Iterable[ScrapedPost]) -> list[RawPost]:
    persisted: list[RawPost] = []
    for post in posts:
        statement = select(RawPost).where(
            RawPost.source == "reddit",
            RawPost.source_post_id == post.source_post_id,
        )
        existing = session.scalar(statement)
        if existing is None:
            existing = RawPost(
                source="reddit",
                source_post_id=post.source_post_id,
                subreddit=post.subreddit,
                title=post.title,
                selftext=post.selftext,
                url=post.url,
                score=post.score,
                num_comments=post.num_comments,
                num_upvotes=post.num_upvotes,
                created_at=post.created_at,
                metadata_json=post.metadata,
            )
            session.add(existing)
        else:
            existing.subreddit = post.subreddit
            existing.title = post.title
            existing.selftext = post.selftext
            existing.url = post.url
            existing.score = post.score
            existing.num_comments = post.num_comments
            existing.num_upvotes = post.num_upvotes
            existing.created_at = post.created_at
            existing.metadata_json = post.metadata
        persisted.append(existing)

    session.flush()
    return persisted


async def score_posts(
    session: Session,
    scoring_service: RiskScoringService,
    post_ids: list[int] | None = None,
    only_unprocessed: bool = True,
) -> list[ScoredPost]:
    statement: Select[tuple[RawPost]] = select(RawPost).options(joinedload(RawPost.scored_post))
    if post_ids:
        statement = statement.where(RawPost.id.in_(post_ids))
    if only_unprocessed:
        statement = statement.where(RawPost.scored_post.is_(None))

    raw_posts = list(session.scalars(statement))
    if not raw_posts:
        return []

    results = await scoring_service.score_texts(
        [post.selftext for post in raw_posts],
        [post.title for post in raw_posts],
    )

    scored_models: list[ScoredPost] = []
    for raw_post, result in zip(raw_posts, results, strict=True):
        scored_post = raw_post.scored_post or ScoredPost(raw_post_id=raw_post.id)
        scored_post.cleaned_title = raw_post.title
        scored_post.cleaned_selftext = result.cleaned_text
        scored_post.vader_title_sentiment = result.vader_title_sentiment
        scored_post.vader_selftext_sentiment = result.vader_selftext_sentiment
        scored_post.vader_sentiment = result.vader_sentiment
        scored_post.crisis_score = result.crisis_score
        scored_post.temporal_score = result.temporal_score
        scored_post.severity_score = result.severity_score
        scored_post.inference_score = result.inference_score
        scored_post.final_risk_score = result.final_risk_score
        scored_post.risk_classification = result.risk_classification
        scored_post.scoring_version = scoring_service.settings.scoring_version
        scored_post.feature_payload = scoring_service.serialize_features(result)
        scored_post.geospatial_payload = asdict(result.geospatial)
        scored_post.embedding = result.embedding
        session.add(scored_post)
        scored_models.append(scored_post)

    session.add(
        ScoringRunAudit(
            scoring_version=scoring_service.settings.scoring_version,
            threshold_high=scoring_service.settings.risk_threshold_high,
            threshold_low=scoring_service.settings.risk_threshold_low,
            embedding_model=scoring_service.settings.jina_model,
            run_metadata={"scored_post_ids": [post.id for post in raw_posts]},
        )
    )
    session.flush()
    return scored_models


def list_posts(
    session: Session,
    start_date=None,
    end_date=None,
    subreddit: str | None = None,
    risk_classification: str | None = None,
) -> list[PostRecord]:
    statement = select(RawPost).options(joinedload(RawPost.scored_post)).order_by(RawPost.created_at.desc())
    if start_date:
        statement = statement.where(RawPost.created_at >= start_date)
    if end_date:
        statement = statement.where(RawPost.created_at <= end_date)
    if subreddit:
        statement = statement.where(RawPost.subreddit == subreddit)
    if risk_classification:
        statement = statement.join(RawPost.scored_post).where(ScoredPost.risk_classification == risk_classification)

    posts = list(session.scalars(statement))
    return [
        PostRecord(
            id=post.id,
            source_post_id=post.source_post_id,
            subreddit=post.subreddit,
            title=post.title,
            selftext=post.selftext,
            url=post.url,
            created_at=post.created_at,
            risk_classification=post.scored_post.risk_classification if post.scored_post else None,
            final_risk_score=post.scored_post.final_risk_score if post.scored_post else None,
        )
        for post in posts
    ]


def get_post(session: Session, post_id: int) -> RawPost | None:
    statement = select(RawPost).options(joinedload(RawPost.scored_post)).where(RawPost.id == post_id)
    return session.scalar(statement)


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    numerator = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = sqrt(sum(a * a for a in left))
    right_norm = sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return numerator / (left_norm * right_norm)


def search_similar_posts(session: Session, query_embedding: list[float], limit: int = 5) -> list[SimilarPostResult]:
    statement = (
        select(RawPost, ScoredPost)
        .join(ScoredPost, RawPost.id == ScoredPost.raw_post_id)
        .where(ScoredPost.embedding.is_not(None))
    )
    rows = session.execute(statement).all()
    ranked = []
    for raw_post, scored_post in rows:
        similarity = _cosine_similarity(list(scored_post.embedding), query_embedding)
        ranked.append(
            SimilarPostResult(
                raw_post_id=raw_post.id,
                source_post_id=raw_post.source_post_id,
                title=raw_post.title,
                subreddit=raw_post.subreddit,
                similarity=similarity,
                risk_classification=scored_post.risk_classification,
            )
        )

    ranked.sort(key=lambda item: item.similarity, reverse=True)
    return ranked[:limit]
