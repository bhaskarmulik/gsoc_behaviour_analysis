from __future__ import annotations

from collections.abc import Generator

from sqlalchemy.orm import Session

from gsoc_backend.config import get_settings
from gsoc_backend.database import get_session_factory
from gsoc_backend.services.embeddings import AsyncJinaEmbeddingClient
from gsoc_backend.services.scoring import RiskScoringService


def get_db_session() -> Generator[Session, None, None]:
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def get_scoring_service() -> RiskScoringService:
    return RiskScoringService(embedding_client=AsyncJinaEmbeddingClient(get_settings()))

