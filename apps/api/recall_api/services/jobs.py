"""Consolidation job lifecycle: idempotent enqueue, atomic claim, retries and dead-lettering.

A job's state lives in Postgres, so a crash never loses it. Redis (see queue.py) only carries
job IDs. A failed job keeps its attempt count and error text. Error text never contains memory
content. After `max_attempts` failures the job becomes `dead`, and is kept for inspection.
"""
from collections.abc import Callable
from datetime import datetime, timezone

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from recall_api.models import ConsolidationJob

Handler = Callable[[Session, ConsolidationJob], dict]
MAX_ERROR_CHARS = 500


def _now() -> datetime:
    return datetime.now(timezone.utc)


def enqueue_job(
    db: Session,
    org_id: str,
    kind: str,
    idempotency_key: str,
    agent_id: str | None = None,
    payload: dict | None = None,
    max_attempts: int = 3,
) -> tuple[ConsolidationJob, bool]:
    """Create a job, or return the existing one with the same key. Returns (job, created)."""
    existing = db.execute(
        select(ConsolidationJob).where(
            ConsolidationJob.organization_id == org_id, ConsolidationJob.idempotency_key == idempotency_key
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing, False
    job = ConsolidationJob(
        organization_id=org_id,
        agent_id=agent_id,
        kind=kind,
        status="queued",
        attempts=0,
        max_attempts=max_attempts,
        payload=payload or {},
        idempotency_key=idempotency_key,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job, True


def claim_job(db: Session, job_id: str) -> bool:
    """Atomically move a queued or failed job to running. Only one worker can win."""
    result = db.execute(
        update(ConsolidationJob)
        .where(ConsolidationJob.id == job_id, ConsolidationJob.status.in_(["queued", "failed"]))
        .values(status="running", attempts=ConsolidationJob.attempts + 1, updated_at=_now())
    )
    db.commit()
    return result.rowcount == 1


def complete_job(db: Session, job: ConsolidationJob, result: dict) -> None:
    job.status = "succeeded"
    job.result = result
    job.last_error = None
    job.updated_at = _now()
    db.commit()


def fail_job(db: Session, job: ConsolidationJob, error: BaseException) -> str:
    message = f"{error.__class__.__name__}: {str(error)}"[:MAX_ERROR_CHARS]
    job.last_error = message
    job.status = "dead" if job.attempts >= job.max_attempts else "failed"
    job.updated_at = _now()
    db.commit()
    return job.status


def run_job(db: Session, job_id: str, handlers: dict[str, Handler]) -> ConsolidationJob | None:
    """Run one job once. Returns the job, or None if another worker already claimed it."""
    if not claim_job(db, job_id):
        return None
    job = db.get(ConsolidationJob, job_id)
    db.refresh(job)
    handler = handlers.get(job.kind)
    try:
        if handler is None:
            raise ValueError(f"No handler registered for job kind '{job.kind}'")
        result = handler(db, job)
    except Exception as exc:  # noqa: BLE001  - every failure is recorded, nothing is swallowed silently
        db.rollback()
        job = db.get(ConsolidationJob, job_id)
        fail_job(db, job, exc)
        return job
    complete_job(db, job, result)
    return job
