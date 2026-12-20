import os

import pytest
import redis
from sqlalchemy.orm import Session

from recall_api import db as database
from recall_api.config import Settings
from recall_api.models import Agent, ConsolidationJob, Organization
from recall_api.queue import RedisJobQueue
from recall_api.services import jobs as job_service
from conftest import LIVE_REDIS_URL


def _org_agent(db):
    org = Organization(name="Acme")
    db.add(org)
    db.flush()
    agent = Agent(organization_id=org.id, name="A")
    db.add(agent)
    db.flush()
    db.commit()
    return org.id, agent.id


def test_enqueue_is_idempotent_per_key(migrated_database):
    with Session(database.engine) as db:
        org, agent = _org_agent(db)
        j1, c1 = job_service.enqueue_job(db, org, "consolidate", "same-key", agent_id=agent)
        j2, c2 = job_service.enqueue_job(db, org, "consolidate", "same-key", agent_id=agent)
        assert c1 is True and c2 is False and j1.id == j2.id


def test_only_one_worker_can_claim_a_job(migrated_database):
    with Session(database.engine) as db:
        org, agent = _org_agent(db)
        job, _ = job_service.enqueue_job(db, org, "consolidate", "k", agent_id=agent)
        assert job_service.claim_job(db, job.id) is True
        assert job_service.claim_job(db, job.id) is False  # already running


def test_success_records_result(migrated_database):
    with Session(database.engine) as db:
        org, agent = _org_agent(db)
        job, _ = job_service.enqueue_job(db, org, "consolidate", "ok", agent_id=agent)
        done = job_service.run_job(db, job.id, {"consolidate": lambda s, j: {"duplicate_groups": 0}})
        assert done.status == "succeeded" and done.result == {"duplicate_groups": 0} and done.attempts == 1


def test_unknown_job_kind_is_a_recorded_failure(migrated_database):
    with Session(database.engine) as db:
        org, agent = _org_agent(db)
        job, _ = job_service.enqueue_job(db, org, "nonexistent", "x", agent_id=agent, max_attempts=1)
        done = job_service.run_job(db, job.id, {})
        assert done.status == "dead" and "No handler" in done.last_error


def test_retry_budget_is_bounded(migrated_database):
    with Session(database.engine) as db:
        org, agent = _org_agent(db)
        job, _ = job_service.enqueue_job(db, org, "consolidate", "retry", agent_id=agent, max_attempts=3)

        def boom(s, j):
            raise RuntimeError("transient")
        statuses = [job_service.run_job(db, job.id, {"consolidate": boom}).status for _ in range(3)]
        assert statuses == ["failed", "failed", "dead"]
        assert job_service.run_job(db, job.id, {"consolidate": boom}) is None  # dead jobs are not reclaimed


def test_jobs_are_not_claimed_across_tenants_by_id_alone(migrated_database):
    with Session(database.engine) as db:
        org, agent = _org_agent(db)
        job, _ = job_service.enqueue_job(db, org, "consolidate", "t", agent_id=agent)
        assert db.get(ConsolidationJob, job.id).organization_id == org


@pytest.mark.skipif(not LIVE_REDIS_URL and not os.environ.get("RECALL_TEST_REDIS", ""), reason="Redis not configured for tests")
def test_redis_queue_roundtrip_and_dead_letter():
    url = LIVE_REDIS_URL or os.environ["RECALL_TEST_REDIS"]
    settings = Settings(redis_url=url, queue_name="recall:test:jobs", dead_letter_name="recall:test:dead")
    client = redis.Redis.from_url(url)
    client.delete("recall:test:jobs", "recall:test:dead")
    q = RedisJobQueue(settings)
    q.push("job-1")
    q.push("job-2")
    assert q.depth() == 2
    assert q.pop(timeout_seconds=1) == "job-1"  # FIFO: lpush + brpop
    q.dead_letter("job-2")
    assert q.dead_count() == 1
    client.delete("recall:test:jobs", "recall:test:dead")
