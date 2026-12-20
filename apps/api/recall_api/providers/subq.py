from typing import Any

import httpx

from recall_api.config import Settings
from recall_api.providers.base import ModelResult, ProviderError, ProviderNotConfigured


class SubQSavantProvider:
    """SubQ Savant via POST {base}/chat/completions (OpenAI-compatible, Bearer auth)."""

    name = "subq-savant"

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        if not settings.subq_api_key:
            raise ProviderNotConfigured("RECALL_SUBQ_API_KEY is not set; Savant reasoning is unavailable.")
        self._settings = settings
        self._client = client or httpx.Client(
            base_url=settings.subq_base_url,
            timeout=settings.subq_timeout_seconds,
            headers={"Authorization": f"Bearer {settings.subq_api_key}"},
        )

    def complete_json(self, system: str, user: str, schema: dict[str, Any], max_tokens: int) -> ModelResult:
        body = {
            "model": self._settings.subq_model,
            "max_tokens": max_tokens,  # counts reasoning tokens too
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "recall_output", "schema": schema, "strict": True},
            },
        }
        try:
            resp = self._client.post("/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise ProviderError(f"Savant request failed: {exc.__class__.__name__}") from exc
        if resp.status_code >= 400:
            raise ProviderError(f"Savant returned HTTP {resp.status_code}")
        data = resp.json()
        choice = data["choices"][0]
        content = choice["message"].get("content")
        if not content:
            raise ProviderError(f"Savant returned no content (finish_reason={choice.get('finish_reason')})")
        usage = data.get("usage", {})
        return ModelResult(
            content=content,
            model_id=data.get("model", self._settings.subq_model),
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            finish_reason=choice.get("finish_reason"),
        )
