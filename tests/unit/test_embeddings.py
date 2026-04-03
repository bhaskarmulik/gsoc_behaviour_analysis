from __future__ import annotations

import asyncio
import pytest

pytest.importorskip("aiohttp")

from gsoc_backend.config import Settings
from gsoc_backend.services.embeddings import AsyncJinaEmbeddingClient


class RecordingClient(AsyncJinaEmbeddingClient):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.payloads: list[dict] = []

    async def _post_embeddings(self, session, payload: dict) -> list[list[float]]:  # type: ignore[override]
        self.payloads.append(payload)
        return [[float(index)] for index, _ in enumerate(payload["input"], start=1)]


async def _exercise_embedding_batches() -> None:
    settings = Settings(
        app_name="test",
        environment="test",
        database_url="sqlite+pysqlite:///:memory:",
        redis_url="redis://localhost:6379/0",
        jina_api_key="token",
        jina_model="jina-embeddings-v3",
        jina_task="classification",
        embedding_batch_size=2,
        embedding_concurrency=1,
        scoring_version="v1",
        risk_threshold_high=5.0,
        risk_threshold_low=1.8,
        sim_diff_path=__import__("pathlib").Path("data/artifacts/sim_diff.npy"),
        reddit_client_id=None,
        reddit_client_secret=None,
        reddit_user_agent=None,
        reddit_username=None,
        reddit_password=None,
        default_subreddits=tuple(),
        default_keywords=tuple(),
        celery_task_always_eager=True,
    )
    client = RecordingClient(settings)
    embeddings = await client.embed_texts(["a", "b", "c"])
    assert len(client.payloads) == 2
    assert len(embeddings) == 3


def test_embedding_client_batches_requests_sync() -> None:
    asyncio.run(_exercise_embedding_batches())
