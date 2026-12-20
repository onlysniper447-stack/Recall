from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from recall_api import db as database
from recall_api.models import Agent, Memory, MemoryRelationship, MemoryVersion, Organization
from recall_api.services.contradictions import classify_pair, detect_for_memory
from recall_api.services.dedupe import content_hash
from recall_api.services.relationships import add_relationship, resolve_relationship
from fastapi import HTTPException

T0 = datetime(2026, 12, 1, tzinfo=timezone.utc)


def _seed(db: Session):
    org = Organization(name="Acme")
    db.add(org)
    db.flush()
    agent = Agent(organization_id=org.id, name="A")
    db.add(agent)
    db.flush()
    return org.id, agent.id


def _mem(db, org, agent, content, days=0, mtype="decision"):
    t = T0 + timedelta(days=days)
    m = Memory(organization_id=org, agent_id=agent, type=mtype, content=content, content_hash=content_hash(content),
               valid_from=t, created_at=t, updated_at=t, extraction_method="developer_provided", metadata_={"verified": True})
    db.add(m)
    db.flush()
    return m


@pytest.mark.parametrize("a,b,label", [
    ("The user selected PostgreSQL.", "The user selected Supabase for this project.", "possible_change"),
    ("The project uses Redis.", "The project uses Redis and Kafka.", "additional_detail"),
    ("The user prefers dark mode.", "The deploy runs on Fridays.", "unrelated"),
])
def test_pair_classification(a, b, label):
    assert classify_pair(a, b).label == label


def test_classifier_limitation_is_documented_by_a_test():
    """Known gap: a preference and a later decision sharing no subject terms are not linked.
    LLM classification is the planned fix. This test pins the current behaviour so it cannot change silently."""
    assert classify_pair("The user prefers PostgreSQL.", "The user selected Supabase for this project.").label == "unrelated"


def test_detected_conflict_is_needs_review_newer_to_older_and_never_auto_superseded(migrated_database):
    with Session(database.engine) as db:
        org, agent = _seed(db)
        old = _mem(db, org, agent, "The user selected PostgreSQL.", days=0)
        new = _mem(db, org, agent, "The user selected Supabase for this project.", days=10)
        db.commit()
        created = detect_for_memory(db, org, agent, new)
        assert len(created) == 1
        rel = db.get(MemoryRelationship, created[0])
        assert rel.source_memory_id == new.id and rel.target_memory_id == old.id
        assert rel.relation_type == "contradicts" and rel.status == "needs_review"
        db.refresh(old)
        assert old.valid_until is None  # history preserved, nothing decided automatically


def test_confirm_supersede_preserves_history_and_dismiss_keeps_row(migrated_database):
    with Session(database.engine) as db:
        org, agent = _seed(db)
        old = _mem(db, org, agent, "The user selected PostgreSQL.", days=0)
        new = _mem(db, org, agent, "The user selected Supabase for this project.", days=10)
        db.commit()
        rel_id = detect_for_memory(db, org, agent, new)[0]
        rel = db.get(MemoryRelationship, rel_id)
        resolve_relationship(db, org, rel, "confirm_supersede")
        db.refresh(old)
        assert old.valid_until is not None
        assert db.query(MemoryVersion).filter_by(memory_id=old.id).count() == 1
        supersedes = db.execute(select(MemoryRelationship).where(MemoryRelationship.relation_type == "supersedes")).scalar_one()
        assert supersedes.source_memory_id == new.id and supersedes.target_memory_id == old.id

        other_old = _mem(db, org, agent, "The user selected Redis.", days=0)
        other_new = _mem(db, org, agent, "The user selected Kafka for this project.", days=5)
        db.commit()
        rid = detect_for_memory(db, org, agent, other_new)[0]
        dismissed = resolve_relationship(db, org, db.get(MemoryRelationship, rid), "dismiss")
        assert dismissed.status == "dismissed"


def test_relationship_rules(migrated_database):
    with Session(database.engine) as db:
        org, agent = _seed(db)
        a = _mem(db, org, agent, "fact a")
        b = _mem(db, org, agent, "fact b")
        db.commit()
        _, created1 = add_relationship(db, org, agent, a.id, b.id, "related_to")
        _, created2 = add_relationship(db, org, agent, a.id, b.id, "related_to")
        db.commit()
        assert created1 is True and created2 is False  # identical triples are not duplicated
        with pytest.raises(ValueError):
            add_relationship(db, org, agent, a.id, a.id, "related_to")
        with pytest.raises(ValueError):
            add_relationship(db, org, agent, a.id, b.id, "invented_type")


def test_cross_tenant_memory_cannot_be_related(migrated_database):
    with Session(database.engine) as db:
        org, agent = _seed(db)
        other_org = Organization(name="Globex")
        db.add(other_org)
        db.flush()
        other_agent = Agent(organization_id=other_org.id, name="B")
        db.add(other_agent)
        db.flush()
        mine = _mem(db, org, agent, "mine")
        theirs = _mem(db, other_org.id, other_agent.id, "theirs")
        db.commit()
        with pytest.raises(HTTPException) as exc:
            add_relationship(db, org, agent, mine.id, theirs.id, "related_to")
        assert exc.value.status_code == 404
