from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from recall_api.models import ConsolidationJob, SourceEvent


def load_events_for_job(db: Session, job: ConsolidationJob) -> list[SourceEvent]:
    """Events for an extraction job: explicit IDs, or a time window, scoped to the job's tenant and agent."""
    payload = job.payload or {}
    stmt = select(SourceEvent).where(
        SourceEvent.organization_id == job.organization_id, SourceEvent.agent_id == job.agent_id
    )
    if payload.get("event_ids"):
        stmt = stmt.where(SourceEvent.id.in_(payload["event_ids"]))
    if payload.get("since"):
        stmt = stmt.where(SourceEvent.occurred_at >= datetime.fromisoformat(payload["since"]))
    if payload.get("until"):
        stmt = stmt.where(SourceEvent.occurred_at <= datetime.fromisoformat(payload["until"]))
    return list(db.execute(stmt.order_by(SourceEvent.occurred_at.asc())).scalars().all())
