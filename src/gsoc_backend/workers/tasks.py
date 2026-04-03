from __future__ import annotations

import asyncio

from gsoc_backend.config import get_settings
from gsoc_backend.constants import DEFAULT_SUBREDDITS
from gsoc_backend.database import init_database, session_scope
from gsoc_backend.services.embeddings import AsyncJinaEmbeddingClient
from gsoc_backend.services.persistence import score_posts, upsert_raw_posts
from gsoc_backend.services.scraper import RedditScraperService, build_reddit_client
from gsoc_backend.services.scoring import RiskScoringService
from gsoc_backend.workers.celery_app import celery_app


@celery_app.task(bind=True, autoretry_for=(Exception,), retry_backoff=True, retry_kwargs={"max_retries": 3})
def ingest_reddit_task(self, payload: dict) -> dict:
    init_database()
    settings = get_settings()
    subreddits = payload.get("subreddits") or list(DEFAULT_SUBREDDITS)
    limit = int(payload.get("limit", 100))
    scraper = RedditScraperService(
        reddit_client=build_reddit_client(settings),
        keywords=settings.default_keywords,
    )
    scraped_posts = scraper.scrape_subreddits(subreddits=subreddits, limit=limit)
    with session_scope() as session:
        persisted = upsert_raw_posts(session, scraped_posts)
        raw_post_ids = [post.id for post in persisted]
    return {"ingested": len(raw_post_ids), "raw_post_ids": raw_post_ids}


@celery_app.task(bind=True, autoretry_for=(Exception,), retry_backoff=True, retry_kwargs={"max_retries": 3})
def score_posts_task(self, payload: dict) -> dict:
    init_database()
    settings = get_settings()
    scoring_service = RiskScoringService(embedding_client=AsyncJinaEmbeddingClient(settings))
    with session_scope() as session:
        scored = asyncio.run(
            score_posts(
                session=session,
                scoring_service=scoring_service,
                post_ids=payload.get("post_ids"),
                only_unprocessed=payload.get("only_unprocessed", True),
            )
        )
        scored_ids = [item.id for item in scored]
    return {"scored": len(scored_ids), "scored_post_ids": scored_ids}

