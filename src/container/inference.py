from __future__ import annotations

import asyncio

from gsoc_backend.config import get_settings
from gsoc_backend.services.embeddings import AsyncJinaEmbeddingClient
from gsoc_backend.services.scoring import RiskScoringService


class InferenceContainer:
    """Compatibility wrapper around the new scoring service."""

    def __init__(self) -> None:
        settings = get_settings()
        self.scoring_service = RiskScoringService(embedding_client=AsyncJinaEmbeddingClient(settings))

    def score_texts(self, texts: list[str], titles: list[str] | None = None):
        return asyncio.run(self.scoring_service.score_texts(texts=texts, titles=titles))
