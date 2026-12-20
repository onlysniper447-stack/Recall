from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RECALL_", env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./recall.db"
    # Savant is optional at boot. When unset, reconstruction endpoints return 503
    # instead of fabricating a result.
    subq_api_key: str | None = None
    subq_base_url: str = "https://api.subq.ai/v1"
    subq_model: str = "subq-savant-1.4"
    subq_timeout_seconds: float = 120.0
    # Rough token budget for one broad-history Savant request (chars / 4 estimate).
    deep_recall_token_budget: int = 3_000_000


@lru_cache
def get_settings() -> Settings:
    return Settings()
