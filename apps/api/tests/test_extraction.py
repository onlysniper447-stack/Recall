import json
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from recall_api import db as database
from recall_api.models import Agent, Memory, MemoryRelationship, Organization, SourceEvent
from recall_api.providers.base import ModelResult, ProviderError
from recall_api.services.extraction import ExtractionPolicy, raise_if_incomplete, run_extraction
from recall_api.services import jobs as job_service

T = datetime(2026, 12, 1, tzinfo=timezone.utc)


class ScriptedProvider:
    """Test double for the LLM. Returns scripted responses per call; never a live model."""
    name = "scripted"

    def __init__(self, responses):
        self.responses = list(responses)

    def complete_json(self, system, user, schema, max_tokens):
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return ModelResult(json.dumps(item), "scripted-model-1", 10, 5, "stop")


def _seed(db: Session, contents):
    org = Organization(name="Acme")
    db.add(org)
    db.flush()
    agent = Agent(organization_id=org.id, name="A")
    db.add(agent)
    db.flush()
    events = []
    for i, c in enumerate(contents):
        ev = SourceEvent(organization_id=org.id, agent_id=agent.id, external_id=f"e{i}", content=c, occurred_at=T)
        db.add(ev)
        events.append(ev)
    db.commit()
    return org.id, agent.id, events


def _cand(text, ids, conf=0.9, ctype="fact", inference=False):
    return {"type": ctype, "text": text, "source_event_ids": ids, "confidence": conf, "is_inference": inference}


def test_valid_candidates_are_persisted_with_provenance_and_events_untouched(migrated_database):
    with Session(database.engine) as db:
        org, agent, events = _seed(db, ["The user prefers PostgreSQL.", "The project selected Supabase."])
        before = [(e.id, e.content) for e in events]
        provider = ScriptedProvider([{"candidates": [
            _cand("The user prefers PostgreSQL.", [events[0].id], ctype="preference"),
            _cand("The project selected Supabase.", [events[1].id], ctype="decision"),
        ]}])
        stats = run_extraction(db, provider, org, agent, events, 60_000, ExtractionPolicy())
        assert stats.created == 2
        mems = db.execute(select(Memory).where(Memory.agent_id == agent)).scalars().all()
        assert {m.extraction_method for m in mems} == {"savant_extraction"}
        assert all(m.model_id == "scripted-model-1" for m in mems)
        assert all(m.metadata_["source_event_ids"] for m in mems)
        assert sorted((e.id, e.content) for e in events) == sorted(before)


def test_unknown_evidence_ids_and_invalid_types_are_rejected(migrated_database):
    with Session(database.engine) as db:
        org, agent, events = _seed(db, ["fact one"])
        provider = ScriptedProvider([{"candidates": [
            _cand("ok fact", [events[0].id]),
            _cand("invented evidence", ["not-a-real-id"]),
            _cand("bad type", [events[0].id], ctype="gossip"),
            {"text": "missing fields"},
        ]}])
        stats = run_extraction(db, provider, org, agent, events, 60_000, ExtractionPolicy())
        assert stats.created == 1
        assert stats.rejected_unknown_evidence == 1
        assert stats.rejected_invalid == 2


def test_low_confidence_is_skipped_and_inferences_are_never_verified(migrated_database):
    with Session(database.engine) as db:
        org, agent, events = _seed(db, ["a", "b"])
        provider = ScriptedProvider([{"candidates": [
            _cand("weak claim", [events[0].id], conf=0.2),
            _cand("team probably prefers dark mode", [events[0].id, events[1].id], conf=0.95, inference=True),
        ]}])
        stats = run_extraction(db, provider, org, agent, events, 60_000, ExtractionPolicy(min_confidence=0.5))
        assert stats.below_threshold == 1 and stats.created == 1
        inferred = db.execute(select(Memory).where(Memory.agent_id == agent)).scalar_one()
        assert inferred.confidence <= 0.6
        assert inferred.metadata_["verified"] is False and inferred.metadata_["inference"] is True


def test_rerunning_extraction_detects_duplicates(migrated_database):
    with Session(database.engine) as db:
        org, agent, events = _seed(db, ["The user prefers PostgreSQL."])
        payload = {"candidates": [_cand("The user prefers PostgreSQL.", [events[0].id], ctype="preference")]}
        run_extraction(db, ScriptedProvider([payload]), org, agent, events, 60_000, ExtractionPolicy())
        second = run_extraction(db, ScriptedProvider([payload]), org, agent, events, 60_000, ExtractionPolicy())
        assert second.created == 0 and second.duplicates == 1
        assert db.query(Memory).filter_by(agent_id=agent).count() == 1


def test_a_failed_chunk_is_recorded_and_other_chunks_still_persist(migrated_database):
    with Session(database.engine) as db:
        org, agent, events = _seed(db, ["x" * 500, "y" * 500])
        provider = ScriptedProvider([
            ProviderError("Savant returned HTTP 500"),
            {"candidates": [_cand("second chunk fact", [events[1].id])]},
        ])
        stats = run_extraction(db, provider, org, agent, events, max_chunk_chars=600, policy=ExtractionPolicy())
        assert stats.chunks == 2 and len(stats.failed_chunks) == 1
        assert stats.created == 1
        assert db.query(SourceEvent).filter_by(agent_id=agent).count() == 2  # originals intact


def test_extraction_flags_conflicting_decisions_for_review(migrated_database):
    with Session(database.engine) as db:
        org, agent, events = _seed(db, ["The user selected PostgreSQL.", "The user selected Supabase for this project."])
        provider = ScriptedProvider([{"candidates": [
            _cand("The user selected PostgreSQL.", [events[0].id], ctype="decision"),
            _cand("The user selected Supabase for this project.", [events[1].id], ctype="decision"),
        ]}])
        stats = run_extraction(db, provider, org, agent, events, 60_000, ExtractionPolicy())
        assert stats.created == 2 and stats.conflicts_flagged >= 1
        rel = db.execute(select(MemoryRelationship)).scalar_one()
        assert rel.relation_type == "contradicts" and rel.status == "needs_review"


def test_job_lifecycle_retries_then_dead_letters_and_never_stores_content_in_errors(migrated_database):
    with Session(database.engine) as db:
        org, agent, events = _seed(db, ["secret content that must not leak"])
        job, created = job_service.enqueue_job(db, org, "extract", "k1", agent_id=agent, max_attempts=2)
        assert created
        failing = ScriptedProvider([ProviderError("Savant returned HTTP 503"), ProviderError("Savant returned HTTP 503")])

        def handler(session, j):
            stats = run_extraction(session, failing, org, agent, events, 60_000, ExtractionPolicy())
            raise_if_incomplete(stats)
            return stats.as_dict()

        first = job_service.run_job(db, job.id, {"extract": handler})
        assert first.status == "failed" and first.attempts == 1
        second = job_service.run_job(db, job.id, {"extract": handler})
        assert second.status == "dead" and second.attempts == 2
        assert "secret content" not in (second.last_error or "")
        assert db.query(SourceEvent).filter_by(agent_id=agent).one().content == "secret content that must not leak"
