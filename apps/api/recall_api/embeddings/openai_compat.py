import time
from collections.abc import Callable

import httpx

from recall_api.config import EMBEDDING_DIM, Settings
from recall_api.embeddings.base import EmbeddingError, validate_vectors

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class OpenAICompatibleEmbedder:
    """Any OpenAI-compatible POST {base}/embeddings endpoint. Retries transient failures."""

    name = "openai-compatible"
    lexical_only = False
    BATCH_SIZE_CAP = 256

    def __init__(
        self,
        settings: Settings,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not settings.embedding_api_key:
            raise EmbeddingError("RECALL_EMBEDDING_API_KEY is not set; semantic embeddings are unavailable.")
        self.model_id = settings.embedding_model
        self.dimension = EMBEDDING_DIM
        self._batch = min(settings.embedding_batch_size, self.BATCH_SIZE_CAP)
        self._retries = settings.embedding_max_retries
        self._sleep = sleep
        self._client = client or httpx.Client(
            base_url=settings.embedding_base_url,
            timeout=settings.embedding_timeout_seconds,
            headers={"Authorization": f"Bearer {settings.embedding_api_key}"},
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for start in range(0, len(texts), self._batch):
            out.extend(self._post(texts[start : start + self._batch]))
        return validate_vectors(out, len(texts), self.dimension)

    def _post(self, batch: list[str]) -> list[list[float]]:
        attempt = 0
        while True:
            attempt += 1
            try:
                resp = self._client.post(
                    "/embeddings",
                    json={"model": self.model_id, "input": batch, "dimensions": self.dimension},
                )
            except httpx.TransportError as exc:
                if attempt > self._retries:
                    raise EmbeddingError(f"Embedding transport failed: {exc.__class__.__name__}") from exc
                self._sleep(min(2 ** attempt, 20) * 0.5)
                continue
            if resp.status_code in RETRYABLE_STATUS and attempt <= self._retries:
                self._sleep(min(2 ** attempt, 20) * 0.5)
                continue
            if resp.status_code >= 400:
                raise EmbeddingError(f"Embedding endpoint returned HTTP {resp.status_code}")
            try:
                rows = sorted(resp.json()["data"], key=lambda r: r["index"])
                return [list(map(float, r["embedding"])) for r in rows]
            except (KeyError, TypeError, ValueError) as exc:
                raise EmbeddingError("Embedding response was malformed") from exc
