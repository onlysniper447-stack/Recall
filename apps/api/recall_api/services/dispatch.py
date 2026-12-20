"""Send a job to Redis when configured, otherwise run it inline. Either way the job row is the source of truth."""
from sqlalchemy.orm import Session

from recall_api.config import Settings
from recall_api.models import ConsolidationJob
from recall_api.queue import RedisJobQueue
from recall_api.services import jobs as job_service


def dispatch(db: Session, settings: Settings, job: ConsolidationJob) -> ConsolidationJob:
    if settings.redis_url:
        RedisJobQueue(settings).push(job.id)
        db.refresh(job)
        return job
    from recall_api.worker import build_handlers  # local import avoids a circular dependency

    return job_service.run_job(db, job.id, build_handlers()) or job
