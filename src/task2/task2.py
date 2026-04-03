from __future__ import annotations

import asyncio

from gsoc_backend.config import get_settings
from gsoc_backend.database import init_database, session_scope
from gsoc_backend.services.embeddings import AsyncJinaEmbeddingClient
from gsoc_backend.services.persistence import score_posts
from gsoc_backend.services.scoring import RiskScoringService


def main() -> None:
    settings = get_settings()
    init_database()
    scoring_service = RiskScoringService(embedding_client=AsyncJinaEmbeddingClient(settings))
    with session_scope() as session:
        scored = asyncio.run(score_posts(session=session, scoring_service=scoring_service))
    print(f"Scored {len(scored)} posts with version {settings.scoring_version}")


if __name__ == "__main__":
    main()
