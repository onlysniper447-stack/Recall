from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from recall_api import db as database
from recall_api.config import EMBEDDING_DIM
from recall_api.embeddings.base import EmbeddingError
from recall_api.models import Agent, Memory, MemoryEmbedding, MemoryRelationship, Organization
from recall_api.services.embedding_service import embed_memories
from recall_api.services.retrieval import hybrid_recall

NOW = datetime(2026, 12, 20, tzinfo=timezone.utc)


def _axis(i: int) -> list[float]:
    v = [0.0] * EMBEDDING_DIM
    v[i] = 1.0
    return v


class SemanticDouble:
    """Test double for a semantic model. Maps known phrases to hand-chosen vectors.

    It exists to test the retrieval logic only. It is not a real model and proves nothing about
    real semantic quality. See the live test that is skipped without credentials.
    """
    name = "semantic-double"
    lexical_only = False
    model_id = "semantic-double-v1"
    dimension = EMBEDDING_DIM
    VECTORS = {
        "The project selected Supabase.": _axis(0),
        "Which database platform did we choose?": _axis(0),
        "The team went to lunch.": _axis(5),
    }

    def embed(self, texts):
        return [self.VECTORS.get(t, _axis(9)) for t in texts]


def _seed(db: Session):
    org = Organization(name="Acme")
    db.add(org)
    db.flush()
    agent = Agent(organization_id=org.id, name="A")
    db.add(agent)
    db.flush()
    return org.id, agent.id


def _mem(db, org, agent, content, *, days_ago=0, importance=0.5, confidence=1.0, mtype="fact", verified=True, chash=None):
    from recall_api.services.dedupe import content_hash
    when = NOW - timedelta(days=days_ago)
    m = Memory(organization_id=org, agent_id=agent, type=mtype, content=content, importance=importance,
               confidence=confidence, valid_from=when, created_at=when, updated_at=when,
               content_hash=chash or content_hash(content), extraction_method="developer_provided",
               metadata_={"verified": verified})
    db.add(m)
    db.flush()
    return m


def test_semantically_related_phrase_is_retrieved_without_shared_keywords(migrated_database):
    with Session(database.engine) as db:
        org, agent = _seed(db)
        relevant = _mem(db, org, agent, "The project selected Supabase.")
        _mem(db, org, agent, "The team went to lunch.")
        db.commit()
        embed_memories(db, org, agent, SemanticDouble())
        res = hybrid_recall(db, org, agent, "Which database platform did we choose?",
                            embedder=SemanticDouble(), now=NOW)
        assert res.semantic_used is True
        assert res.hits and res.hits[0].memory.id == relevant.id
        assert res.hits[0].breakdown["keyword"] == 0.0  # no shared keyword; retrieved through vectors
        assert res.hits[0].breakdown["semantic"] > 0.9


def test_lexical_fallback_when_no_semantic_provider(migrated_database):
    with Session(database.engine) as db:
        org, agent = _seed(db)
        _mem(db, org, agent, "The project selected Supabase.")
        db.commit()
        res = hybrid_recall(db, org, agent, "which platform did we select", embedder=None, now=NOW)
        assert res.semantic_used is False and res.embedder is None
        assert res.hits and res.hits[0].breakdown["semantic"] is None


def test_superseded_memory_cannot_outrank_current_even_with_identical_vectors(migrated_database):
    with Session(database.engine) as db:
        org, agent = _seed(db)
        old = _mem(db, org, agent, "The project selected PostgreSQL.", days_ago=30)
        new = _mem(db, org, agent, "The project selected Supabase.", days_ago=1)
        db.commit()
        # Identical vectors for both, so only the currency rules can separate them.
        for m in (old, new):
            db.add(MemoryEmbedding(memory_id=m.id, organization_id=org, agent_id=agent,
                                   model_id="semantic-double-v1", dimension=EMBEDDING_DIM, embedding=_axis(0)))
        db.add(MemoryRelationship(organization_id=org, agent_id=agent, source_memory_id=new.id,
                                  target_memory_id=old.id, relation_type="supersedes", status="active",
                                  confidence=1.0, origin="developer"))
        db.commit()
        res = hybrid_recall(db, org, agent, "Which database platform did we choose?",
                            embedder=SemanticDouble(), now=NOW)
        ids = [h.memory.id for h in res.hits]
        assert ids[0] == new.id
        assert res.hits[ids.index(old.id)].breakdown["superseded"] is True


def test_unverified_inference_ranks_below_verified_fact(migrated_database):
    with Session(database.engine) as db:
        org, agent = _seed(db)
        inference = _mem(db, org, agent, "The team likely uses Postgres.", verified=False)
        fact = _mem(db, org, agent, "The team uses Postgres for billing.", verified=True)
        db.commit()
        res = hybrid_recall(db, org, agent, "team uses postgres", now=NOW)
        assert [h.memory.id for h in res.hits][0] == fact.id
        assert inference.id in [h.memory.id for h in res.hits]


def test_recency_and_importance_adjust_ranking(migrated_database):
    with Session(database.engine) as db:
        org, agent = _seed(db)
        stale = _mem(db, org, agent, "deploy target is staging", days_ago=700, importance=0.2)
        fresh = _mem(db, org, agent, "deploy target is production", days_ago=2, importance=0.9)
        db.commit()
        res = hybrid_recall(db, org, agent, "deploy target", now=NOW)
        assert res.hits[0].memory.id == fresh.id
        assert res.hits[0].breakdown["recency"] > res.hits[-1].breakdown["recency"]


def test_duplicates_collapse_to_one_result(migrated_database):
    with Session(database.engine) as db:
        org, agent = _seed(db)
        _mem(db, org, agent, "Use PostgreSQL 16.")
        _mem(db, org, agent, "use  postgresql 16.")  # same normalized content
        db.commit()
        res = hybrid_recall(db, org, agent, "postgresql 16", now=NOW)
        assert len(res.hits) == 1


def test_type_and_confidence_filters(migrated_database):
    with Session(database.engine) as db:
        org, agent = _seed(db)
        _mem(db, org, agent, "prefers dark mode", mtype="preference", confidence=0.9)
        _mem(db, org, agent, "prefers light mode", mtype="fact", confidence=0.9)
        _mem(db, org, agent, "prefers mono font", mtype="preference", confidence=0.2)
        db.commit()
        res = hybrid_recall(db, org, agent, "prefers", memory_types=["preference"], min_confidence=0.5, now=NOW)
        assert [h.memory.content for h in res.hits] == ["prefers dark mode"]


def test_embedder_failure_is_raised_not_hidden(migrated_database):
    class Broken(SemanticDouble):
        def embed(self, texts):
            raise EmbeddingError("down")
    with Session(database.engine) as db:
        org, agent = _seed(db)
        import pytest
        with pytest.raises(EmbeddingError):
            hybrid_recall(db, org, agent, "anything", embedder=Broken(), now=NOW)
