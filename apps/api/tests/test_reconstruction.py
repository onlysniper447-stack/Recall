import json
from types import SimpleNamespace

import httpx
import pytest

from recall_api.config import Settings
from recall_api.providers.base import ModelResult, ProviderError
from recall_api.providers.subq import SubQSavantProvider
from recall_api.services import reconstruction as rec


class FakeProvider:
    name = "fake"

    def __init__(self, payload):
        self.payload = payload
        self.last_user = None

    def complete_json(self, system, user, schema, max_tokens):
        self.last_user = user
        return ModelResult(json.dumps(self.payload), "fake-1", 10, 5, "stop")


def _events(n):
    from datetime import datetime, timezone
    return [SimpleNamespace(id=f"e{i}", content=f"event {i}", occurred_at=datetime(2026, 12, 1, tzinfo=timezone.utc)) for i in range(n)]


def test_validate_output_drops_unknown_evidence_ids():
    raw = {"facts": [{"text": "x", "evidence_ids": ["e1", "ghost"]}], "inferences": [],
           "conflicts": [{"description": "d", "evidence_ids": ["ghost2"]}]}
    cleaned, rejected = rec.validate_output(raw, {"e1"})
    assert cleaned["facts"][0]["evidence_ids"] == ["e1"]
    assert cleaned["conflicts"][0]["evidence_ids"] == []
    assert set(rejected) == {"ghost", "ghost2"}


def test_budget_truncation_is_reported_as_partial():
    events = _events(50)
    kept, omitted = rec.fit_to_budget(events, budget=200)
    assert 0 < len(kept) < 50 and omitted == 50 - len(kept)


def test_reconstruct_reports_partial_coverage_and_rejects_fake_ids():
    settings = Settings(deep_recall_token_budget=10_000_000)
    provider = FakeProvider({"summary": "s", "facts": [{"text": "f", "evidence_ids": ["e0", "invented"]}],
                             "inferences": [], "unresolved": [], "conflicts": []})
    out = rec.reconstruct(provider, settings, "history?", _events(3), omitted_before_budget=2)
    assert out["coverage"] == "partial"
    assert out["events_omitted"] == 2
    assert out["rejected_evidence_ids"] == ["invented"]
    assert out["answer"]["facts"][0]["evidence_ids"] == ["e0"]


def test_event_content_is_wrapped_as_untrusted_data():
    prompt = rec.build_user_prompt("q", _events(1))
    assert '<event id="e0"' in prompt


def test_subq_provider_posts_to_chat_completions_and_surfaces_errors():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(500, json={"error": "boom"})

    client = httpx.Client(base_url="https://api.subq.ai/v1", transport=httpx.MockTransport(handler),
                          headers={"Authorization": "Bearer k"})
    settings = Settings(subq_api_key="k")
    prov = SubQSavantProvider(settings, client=client)
    with pytest.raises(ProviderError):
        prov.complete_json("sys", "usr", {"type": "object"}, 100)
    assert seen["url"] == "https://api.subq.ai/v1/chat/completions"
    assert seen["auth"] == "Bearer k"
    assert seen["body"]["model"] == "subq-savant-1.4"
    assert seen["body"]["max_tokens"] == 100
