"""Live integration tests. They call real services and are SKIPPED unless credentials are set.

A skipped test is not a passing live test. The report must say so explicitly.
"""
import os

import pytest

from conftest import LIVE_EMBEDDING_KEY, LIVE_SUBQ_KEY

requires_subq = pytest.mark.skipif(not LIVE_SUBQ_KEY, reason="RECALL_SUBQ_API_KEY not set: live SubQ tests not run")
requires_embedding = pytest.mark.skipif(not LIVE_EMBEDDING_KEY, reason="RECALL_EMBEDDING_API_KEY not set: live embedding tests not run")


@requires_embedding
def test_live_semantic_match_without_shared_keywords():
    from recall_api.config import Settings
    from recall_api.embeddings.openai_compat import OpenAICompatibleEmbedder
    emb = OpenAICompatibleEmbedder(Settings(embedding_api_key=LIVE_EMBEDDING_KEY,
                                            embedding_model=os.environ.get("RECALL_EMBEDDING_MODEL", "text-embedding-3-small")))
    stored, query, unrelated = emb.embed(["The project selected Supabase.", "Which database platform did we choose?", "The team went to lunch."])
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))  # noqa: E731
    assert dot(query, stored) > dot(query, unrelated)


@requires_subq
def test_live_savant_structured_extraction_returns_valid_json():
    from recall_api.config import Settings
    from recall_api.providers.subq import SubQSavantProvider
    from recall_api.services.extraction import EXTRACTION_SCHEMA, SYSTEM_PROMPT
    import json
    prov = SubQSavantProvider(Settings(subq_api_key=LIVE_SUBQ_KEY))
    user = ('Events:\n<event id="e1" occurred_at="2026-12-01T00:00:00Z">"The user prefers PostgreSQL."</event>\n'
            '<event id="e2" occurred_at="2026-12-15T00:00:00Z">"The project selected Supabase for billing."</event>')
    result = prov.complete_json(SYSTEM_PROMPT, user, EXTRACTION_SCHEMA, max_tokens=4000)
    parsed = json.loads(result.content)
    assert isinstance(parsed["candidates"], list)
    for c in parsed["candidates"]:
        assert set(c["source_event_ids"]) <= {"e1", "e2"}  # evidence IDs must come from the input
    assert result.model_id and result.completion_tokens > 0
