import math

import httpx
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from recall_api import db as database
from recall_api.config import EMBEDDING_DIM, Settings
from recall_api.embeddings.base import EmbeddingError, validate_vectors
from recall_api.embeddings.hashing import HashingEmbedder
from recall_api.embeddings.openai_compat import OpenAICompatibleEmbedder
from recall_api.models import Agent, Memory, MemoryEmbedding, Organization
from recall_api.services.embedding_service import embed_memories, embedding_status


def _unit(i: int) -> list[float]:
    v = [0.0] * EMBEDDING_DIM
    v[i] = 1.0
    return v


class EmbedDouble:
    """Deterministic test double that is NOT a real embedding model. Used to test the pipeline only."""
    name = "test-double"
    lexical_only = False

    def __init__(self, model_id="test-double-v1", fail_on_call=None):
        self.model_id = model_id
        self.dimension = EMBEDDING_DIM
        self.calls = 0
        self.fail_on_call = fail_on_call

    def embed(self, texts):
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise EmbeddingError("simulated outage")
        return [_unit(len(t) % EMBEDDING_DIM) for t in texts]


def _seed(db: Session, n: int = 3) -> tuple[str, str, list[str]]:
    org = Organization(name="Acme")
    db.add(org)
    db.flush()
    agent = Agent(organization_id=org.id, name="A")
    db.add(agent)
    db.flush()
    ids = []
    for i in range(n):
        m = Memory(organization_id=org.id, agent_id=agent.id, type="fact", content=f"fact number {i}",
                   content_hash=f"h{i}", extraction_method="developer_provided")
        db.add(m)
        db.flush()
        ids.append(m.id)
    db.commit()
    return org.id, agent.id, ids


def test_hashing_embedder_is_deterministic_unit_length_and_lexical():
    e = HashingEmbedder()
    a, b = e.embed(["Supabase database", "Supabase database"])
    assert a == b
    assert len(a) == EMBEDDING_DIM
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0, rel_tol=1e-9)
    near, far = e.embed(["selected Supabase", "weather on mars"])
    q = e.embed(["Supabase"])[0]
    dot = lambda x, y: sum(i * j for i, j in zip(x, y))  # noqa: E731
    assert dot(q, near) > dot(q, far)


def test_validate_vectors_rejects_bad_output():
    with pytest.raises(EmbeddingError):
        validate_vectors([[0.0] * 10], 1, EMBEDDING_DIM)
    with pytest.raises(EmbeddingError):
        validate_vectors([], 1, EMBEDDING_DIM)
    bad = [0.0] * EMBEDDING_DIM
    bad[0] = float("nan")
    with pytest.raises(EmbeddingError):
        validate_vectors([bad], 1, EMBEDDING_DIM)


def _openai_settings(**overrides) -> Settings:
    base = dict(embedding_api_key="k", embedding_model="embed-test", embedding_base_url="https://emb.example/v1",
                embedding_batch_size=2, embedding_max_retries=2)
    base.update(overrides)
    return Settings(**base)


def test_openai_compatible_embedder_batches_orders_and_sends_dimensions():
    bodies = []

    def handler(req: httpx.Request) -> httpx.Response:
        import json
        body = json.loads(req.content)
        bodies.append(body)
        data = [{"index": i, "embedding": _unit(i)} for i in reversed(range(len(body["input"])))]
        return httpx.Response(200, json={"data": data})

    client = httpx.Client(base_url="https://emb.example/v1", transport=httpx.MockTransport(handler))
    emb = OpenAICompatibleEmbedder(_openai_settings(), client=client, sleep=lambda _: None)
    vectors = emb.embed(["a", "b", "c"])
    assert len(vectors) == 3 and len(bodies) == 2  # batch size 2
    assert all(b["dimensions"] == EMBEDDING_DIM and b["model"] == "embed-test" for b in bodies)
    assert vectors[0] == _unit(0)  # index ordering restored within each batch


def test_openai_compatible_embedder_retries_transient_errors_then_succeeds():
    calls = {"n": 0}

    def handler(req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={})
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": _unit(0)}]})

    client = httpx.Client(base_url="https://emb.example/v1", transport=httpx.MockTransport(handler))
    emb = OpenAICompatibleEmbedder(_openai_settings(), client=client, sleep=lambda _: None)
    assert emb.embed(["x"]) == [_unit(0)]
    assert calls["n"] == 2


def test_openai_compatible_embedder_fails_fast_on_client_error_and_malformed_body():
    client = httpx.Client(base_url="https://emb.example/v1",
                          transport=httpx.MockTransport(lambda r: httpx.Response(401, json={})))
    with pytest.raises(EmbeddingError, match="401"):
        OpenAICompatibleEmbedder(_openai_settings(), client=client, sleep=lambda _: None).embed(["x"])

    client = httpx.Client(base_url="https://emb.example/v1",
                          transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"oops": 1})))
    with pytest.raises(EmbeddingError, match="malformed"):
        OpenAICompatibleEmbedder(_openai_settings(), client=client, sleep=lambda _: None).embed(["x"])


def test_openai_compatible_embedder_requires_key():
    with pytest.raises(EmbeddingError):
        OpenAICompatibleEmbedder(Settings(embedding_api_key=None))


def test_vectors_persist_in_pgvector_and_reembed_is_explicit(migrated_database):
    with Session(database.engine) as db:
        org_id, agent_id, ids = _seed(db)
        first = embed_memories(db, org_id, agent_id, EmbedDouble("model-a"))
        assert first.embedded == 3 and first.skipped_current == 0
        again = embed_memories(db, org_id, agent_id, EmbedDouble("model-a"))
        assert again.embedded == 0 and again.skipped_current == 3  # no needless re-embedding
        rows = db.execute(select(MemoryEmbedding).where(MemoryEmbedding.agent_id == agent_id)).scalars().all()
        assert len(rows) == 3 and all(len(r.embedding) == EMBEDDING_DIM for r in rows)
        assert {r.model_id for r in rows} == {"model-a"}

        upgraded = embed_memories(db, org_id, agent_id, EmbedDouble("model-b"), reembed=True)
        assert upgraded.embedded == 3
        status = embedding_status(db, org_id, agent_id, "model-b")
        assert status["embedded_with_current_model"] == 3 and status["missing"] == 0


def test_partial_failure_keeps_completed_batches(migrated_database):
    with Session(database.engine) as db:
        org_id, agent_id, _ = _seed(db, n=5)
        provider = EmbedDouble("model-a", fail_on_call=2)
        with pytest.raises(EmbeddingError):
            embed_memories(db, org_id, agent_id, provider, batch_size=2)
        assert embedding_status(db, org_id, agent_id, "model-a")["embedded_with_current_model"] == 2
