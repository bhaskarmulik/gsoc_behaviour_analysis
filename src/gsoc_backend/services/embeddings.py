from __future__ import annotations

import asyncio
from collections.abc import Sequence

import aiohttp

from gsoc_backend.config import Settings, get_settings


class AsyncJinaEmbeddingClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._url = "https://api.jina.ai/v1/embeddings"

    async def _post_embeddings(self, session: aiohttp.ClientSession, payload: dict) -> list[list[float]]:
        headers = {"Authorization": f"Bearer {self.settings.jina_api_key}"} if self.settings.jina_api_key else {}
        async with session.post(self._url, headers=headers, json=payload, timeout=aiohttp.ClientTimeout(total=60)) as response:
            response.raise_for_status()
            body = await response.json()
        return [item["embedding"] for item in body["data"]]

    async def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.settings.jina_api_key:
            raise RuntimeError("JINA_API_KEY is required for embedding requests")

        batch_size = max(1, self.settings.embedding_batch_size)
        semaphore = asyncio.Semaphore(max(1, self.settings.embedding_concurrency))
        batches = [list(texts[index : index + batch_size]) for index in range(0, len(texts), batch_size)]

        async with aiohttp.ClientSession() as session:
            async def submit(batch: list[str]) -> list[list[float]]:
                payload = {"input": batch, "model": self.settings.jina_model, "task": self.settings.jina_task}
                async with semaphore:
                    return await self._post_embeddings(session, payload)

            results = await asyncio.gather(*(submit(batch) for batch in batches))

        embeddings: list[list[float]] = []
        for batch_result in results:
            embeddings.extend(batch_result)
        return embeddings

    def embed_texts_sync(self, texts: Sequence[str]) -> list[list[float]]:
        return asyncio.run(self.embed_texts(texts))

