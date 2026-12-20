"""Background worker: `python -m recall_api.worker`. Consumes job IDs from Redis."""
import logging

from sqlalchemy.orm import Session

from recall_api import db as database
from recall_api.config import get_settings
from recall_api.embeddings.factory import build_embedder
from recall_api.models import ConsolidationJob, Memory
from recall_api.providers.base import ProviderNotConfigured
from recall_api.providers.subq import SubQSavantProvider
from recall_api.queue import RedisJobQueue
from recall_api.services import jobs as job_service
from recall_api.services.consolidation import run_consolidation
from recall_api.services.contradictions import detect_for_memory
from recall_api.services.embedding_service import embed_memories
from recall_api.services.extraction import ExtractionPolicy, raise_if_incomplete, run_extraction
from recall_api.services.jobs import Handler
from recall_api.services.event_loader import load_events_for_job

log = logging.getLogger("recall.worker")


def build_handlers() -> dict[str, Handler]:
    settings = get_settings()

    def extract(db: Session, job: ConsolidationJob) -> dict:
        provider = SubQSavantProvider(settings)  # raises ProviderNotConfigured without a key
        events = load_events_for_job(db, job)
        stats = run_extraction(
            db, provider, job.organization_id, job.agent_id, events,
            settings.extraction_chunk_chars, ExtractionPolicy(min_confidence=settings.extraction_min_confidence),
        )
        raise_if_incomplete(stats)  # partial runs are retried; duplicates are skipped on the next run
        return stats.as_dict()

    def embed(db: Session, job: ConsolidationJob) -> dict:
        embedder = build_embedder(settings)
        ids = job.payload.get("memory_ids") if job.payload else None
        res = embed_memories(db, job.organization_id, job.agent_id, embedder, memory_ids=ids,
                             reembed=bool(job.payload and job.payload.get("reembed")))
        return {"embedded": res.embedded, "skipped_current": res.skipped_current, "model_id": res.model_id}

    def contradictions(db: Session, job: ConsolidationJob) -> dict:
        ids = (job.payload or {}).get("memory_ids", [])
        created: list[str] = []
        for mid in ids:
            mem = db.get(Memory, mid)
            if mem is not None and mem.organization_id == job.organization_id:
                created.extend(detect_for_memory(db, job.organization_id, job.agent_id, mem))
        return {"relationships_created": created}

    def consolidate(db: Session, job: ConsolidationJob) -> dict:
        return run_consolidation(db, job.organization_id, job.agent_id)

    return {"extract": extract, "embed": embed, "contradictions": contradictions, "consolidate": consolidate}


def main() -> None:  # pragma: no cover - long-running loop
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    if not settings.redis_url:
        raise SystemExit("RECALL_REDIS_URL must be set to run the worker")
    database.init_engine()
    queue = RedisJobQueue(settings)
    handlers = build_handlers()
    log.info("worker started")
    while True:
        job_id = queue.pop(timeout_seconds=5)
        if job_id is None:
            continue
        with database.SessionLocal() as db:
            try:
                job = job_service.run_job(db, job_id, handlers)
            except ProviderNotConfigured as exc:
                log.warning("job %s not runnable: %s", job_id, exc)
                job = None
            if job is None:
                continue
            log.info("job %s kind=%s status=%s attempts=%s", job.id, job.kind, job.status, job.attempts)
            if job.status == "failed":
                queue.push(job_id)  # retry; attempts are bounded by max_attempts
            elif job.status == "dead":
                queue.dead_letter(job_id)


if __name__ == "__main__":  # pragma: no cover
    main()
