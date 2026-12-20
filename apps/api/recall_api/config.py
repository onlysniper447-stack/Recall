from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

# Fixed column width for pgvector storage. Changing it requires a new migration.
EMBEDDING_DIM = 384


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RECALL_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://recall:recall@localhost:5432/recall"
    # Run Alembic migrations at app startup. Off by default; prefer running `alembic upgrade head`.
    auto_migrate: bool = False

    # SubQ Savant (chat completions). Leave the key unset and reasoning endpoints return 503.
    subq_api_key: str | None = None
    subq_base_url: str = "https://api.subq.ai/v1"
    subq_model: str = "subq-savant-1.4"
    subq_timeout_seconds: float = 120.0
    deep_recall_token_budget: int = 3_000_000

    # Embeddings are provider-independent and not served by SubQ.
    # "hashing" is a lexical dev fallback, NOT semantic. Use "openai" (or any OpenAI-compatible
    # /embeddings endpoint) for real semantic retrieval.
    embedding_provider: Literal["hashing", "openai"] = "hashing"
    embedding_model: str = "text-embedding-3-small"
    embedding_base_url: str = "https://api.openai.com/v1"
    embedding_api_key: str | None = None
    embedding_timeout_seconds: float = 60.0
    embedding_batch_size: int = 64
    embedding_max_retries: int = 3

    extraction_min_confidence: float = 0.5
    extraction_chunk_chars: int = 60_000

    # Redis is optional. Without it, jobs run inline in the request.
    redis_url: str | None = None
    queue_name: str = "recall:jobs"
    dead_letter_name: str = "recall:jobs:dead"
    job_max_attempts: int = 3


@lru_cache
def get_settings() -> Settings:
    return Settings()
