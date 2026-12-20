from dataclasses import dataclass
from typing import Any, Protocol


class ProviderError(Exception):
    """Raised when a model provider cannot produce a usable answer. Never swallowed."""


class ProviderNotConfigured(ProviderError):
    pass


@dataclass(frozen=True)
class ModelResult:
    content: str
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None


class LLMProvider(Protocol):
    name: str

    def complete_json(self, system: str, user: str, schema: dict[str, Any], max_tokens: int) -> ModelResult:
        """Return model text constrained to `schema`. Raises ProviderError on any failure."""
        ...
