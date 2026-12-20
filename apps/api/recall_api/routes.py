import hashlib
import json
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from recall_api import schemas as s
from recall_api.config import Settings, get_settings
from recall_api.db import get_session
from recall_api.embeddings.base import EmbeddingError
from recall_api.embeddings.factory import build_embedder, embedding_model_id
from recall_api.models import Agent, Memory, MemoryVersion, SourceEvent
from recall_api.providers.base import LLMProvider, ProviderNotConfigured
from recall_api.providers.subq import SubQSavantProvider
from recall_api.security import generate_api_key
from recall_api.services import jobs as job_service
from recall_api.services import memory_store, reconstruction, relationships
from recall_api.services.access import current_org_id, load_agent
from recall_api.services.contradictions import detect_for_memory
from recall_api.services.dispatch import dispatch
from recall_api.services.embedding_service import embedding_status
from recall_api.services.models_api import memory_out
from recall_api.services.retrieval import hybrid_recall
from recall_api.models import Organization, ApiKey, MemoryRelationship, ConsolidationJob

router = APIRouter(prefix="/v1")


def get_provider(settings: Settings = Depends(get_settings)) -> LLMProvider:
    return SubQSavantProvider(settings)  # raises ProviderNotConfigured when no key is set


def _job_out(job: ConsolidationJob) -> dict:
    return s.JobOut.model_validate(job).model_dump(mode="json")


def _memory_or_404(db: Session, org_id: str, memory_id: str) -> Memory:
    mem = db.execute(select(Memory).where(Memory.id == memory_id, Memory.organization_id == org_id)).scalar_one_or_none()
    if mem is None:
        raise HTTPException(404, detail={"code": "memory_not_found", "message": "Memory not found."})
    return mem


# ---- workspaces and agents --------------------------------------------------

@router.post("/workspaces", response_model=s.WorkspaceOut, status_code=201)
def create_workspace(body: s.WorkspaceCreate, db: Session = Depends(get_session)):
    org = Organization(name=body.name)
    db.add(org)
    db.flush()
    plaintext, key_hash, prefix = generate_api_key()
    db.add(ApiKey(organization_id=org.id, key_hash=key_hash, prefix=prefix))
    db.commit()
    return s.WorkspaceOut(organization_id=org.id, api_key=plaintext, key_prefix=prefix)


@router.post("/agents", response_model=s.AgentOut, status_code=201)
def create_agent(body: s.AgentCreate, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    agent = Agent(organization_id=org_id, name=body.name, description=body.description)
    db.add(agent)
    memory_store.audit(db, org_id, "agent.created", agent.id)
    db.commit()
    return agent


@router.get("/agents", response_model=dict)
def list_agents(
    org_id: str = Depends(current_org_id),
    db: Session = Depends(get_session),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    rows = db.execute(
        select(Agent).where(Agent.organization_id == org_id).order_by(Agent.created_at.desc())
        .limit(limit).offset(offset)
    ).scalars().all()
    return {"data": [s.AgentOut.model_validate(a).model_dump(mode="json") for a in rows], "limit": limit, "offset": offset}


@router.get("/agents/{agent_id}", response_model=s.AgentOut)
def get_agent(agent_id: str, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    return load_agent(db, org_id, agent_id)


# ---- memories ---------------------------------------------------------------

def _after_create(db: Session, settings: Settings, org_id: str, memories: list[Memory]) -> None:
    """Conflict checks run inline (cheap, no external calls). Embedding runs as a job, isolated from the write."""
    for mem in memories:
        detect_for_memory(db, org_id, mem.agent_id, mem)
    ids = [m.id for m in memories]
    digest = hashlib.sha256(json.dumps(sorted(ids)).encode()).hexdigest()[:32]
    job, created = job_service.enqueue_job(
        db, org_id, "embed", f"embed:{digest}:{embedding_model_id(settings)}",
        agent_id=memories[0].agent_id, payload={"memory_ids": ids}, max_attempts=settings.job_max_attempts,
    )
    if created:
        dispatch(db, settings, job)


@router.post("/memories", response_model=s.MemoryOut, status_code=201)
def create_memory(
    body: s.MemoryCreate,
    org_id: str = Depends(current_org_id),
    db: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
):
    load_agent(db, org_id, body.agent_id)
    created, _ = memory_store.create_memories(db, org_id, body.agent_id, [body])
    _after_create(db, settings, org_id, created)
    return memory_out(created[0])


@router.post("/memories/batch", response_model=s.BatchResult, status_code=201)
def create_memories_batch(
    body: s.MemoryBatch,
    org_id: str = Depends(current_org_id),
    db: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
):
    agent_ids = {m.agent_id for m in body.memories}
    for aid in agent_ids:
        load_agent(db, org_id, aid)
    created: list[Memory] = []
    duplicates = 0
    for aid in agent_ids:
        items = [m for m in body.memories if m.agent_id == aid]
        mems, dup = memory_store.create_memories(db, org_id, aid, items)
        created.extend(mems)
        duplicates += dup
    if created:
        _after_create(db, settings, org_id, created)
    return s.BatchResult(created=[memory_out(m) for m in created], duplicates_skipped=duplicates)


@router.get("/memories/{memory_id}", response_model=s.MemoryOut)
def get_memory(memory_id: str, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    return memory_out(_memory_or_404(db, org_id, memory_id))


@router.patch("/memories/{memory_id}", response_model=s.MemoryOut)
def patch_memory(memory_id: str, body: s.MemoryPatch, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    mem = _memory_or_404(db, org_id, memory_id)
    return memory_out(memory_store.patch_memory(db, org_id, mem, body))


@router.delete("/memories/{memory_id}", status_code=204)
def delete_memory(memory_id: str, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    """Soft delete: archives the memory. Source events, versions and relationships are retained."""
    mem = _memory_or_404(db, org_id, memory_id)
    memory_store.archive_memory(db, org_id, mem)


@router.get("/memories/{memory_id}/versions")
def memory_versions(memory_id: str, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    _memory_or_404(db, org_id, memory_id)
    rows = db.execute(
        select(MemoryVersion).where(MemoryVersion.memory_id == memory_id).order_by(MemoryVersion.created_at.asc())
    ).scalars().all()
    return {"data": [{"id": v.id, "created_at": v.created_at.isoformat(), "snapshot": v.snapshot} for v in rows]}


# ---- retrieval --------------------------------------------------------------

def _recall(body: s.RecallRequest, org_id: str, db: Session, settings: Settings) -> s.RecallResponse:
    load_agent(db, org_id, body.agent_id)
    try:
        embedder = build_embedder(settings)
    except EmbeddingError:
        embedder = None  # semantic search unavailable; keyword and exact matching still apply
    res = hybrid_recall(
        db, org_id, body.agent_id, body.query, limit=body.limit, as_of=body.as_of,
        memory_types=body.memory_types, min_confidence=body.min_confidence, embedder=embedder,
    )
    hits = []
    for h in res.hits:
        meta = h.memory.metadata_ or {}
        hits.append(s.RecallHit(
            memory=memory_out(h.memory),
            score=h.score,
            breakdown=h.breakdown,
            source={
                "source_event_id": h.memory.source_event_id,
                "source_event_ids": meta.get("source_event_ids", [h.memory.source_event_id] if h.memory.source_event_id else []),
                "extraction_method": h.memory.extraction_method,
                "model_id": h.memory.model_id,
                "valid_from": h.memory.valid_from.isoformat(),
            },
        ))
    return s.RecallResponse(
        semantic_used=res.semantic_used, embedder=res.embedder,
        candidates_considered=res.candidates_considered, truncated=res.truncated, hits=hits,
    )


@router.post("/recall", response_model=s.RecallResponse)
def recall(body: s.RecallRequest, org_id: str = Depends(current_org_id), db: Session = Depends(get_session),
           settings: Settings = Depends(get_settings)):
    return _recall(body, org_id, db, settings)


@router.post("/memories/search", response_model=s.RecallResponse)
def search_memories(body: s.RecallRequest, org_id: str = Depends(current_org_id), db: Session = Depends(get_session),
                    settings: Settings = Depends(get_settings)):
    return _recall(body, org_id, db, settings)


@router.post("/context/reconstruct")
def reconstruct(
    body: s.ReconstructRequest,
    org_id: str = Depends(current_org_id),
    db: Session = Depends(get_session),
    settings: Settings = Depends(get_settings),
    provider: LLMProvider = Depends(get_provider),
):
    load_agent(db, org_id, body.agent_id)
    events, omitted = reconstruction.load_events(db, org_id, body.agent_id, body.since, body.until, body.max_events)
    if not events:
        raise HTTPException(404, detail={"code": "no_history", "message": "No recorded events in scope."})
    result = reconstruction.reconstruct(provider, settings, body.query, events, omitted)
    memory_store.audit(db, org_id, "context.reconstructed", body.agent_id)
    db.commit()
    return result


# ---- intelligence: extraction, embeddings, consolidation, jobs --------------

@router.post("/agents/{agent_id}/extract", status_code=202)
def extract(agent_id: str, body: s.ExtractRequest, org_id: str = Depends(current_org_id),
            db: Session = Depends(get_session), settings: Settings = Depends(get_settings)):
    load_agent(db, org_id, agent_id)
    if not settings.subq_api_key:
        raise HTTPException(503, detail={"code": "provider_not_configured", "message": "RECALL_SUBQ_API_KEY is not set."})
    payload = {
        "event_ids": body.event_ids,
        "since": body.since.isoformat() if body.since else None,
        "until": body.until.isoformat() if body.until else None,
    }
    key = "extract:" + hashlib.sha256(json.dumps([agent_id, payload], sort_keys=True).encode()).hexdigest()
    job, created = job_service.enqueue_job(db, org_id, "extract", key, agent_id=agent_id, payload=payload,
                                           max_attempts=settings.job_max_attempts)
    if created:
        dispatch(db, settings, job)
    return _job_out(job)


@router.post("/agents/{agent_id}/embeddings", status_code=202)
def embed_agent(agent_id: str, body: s.EmbedRequest, org_id: str = Depends(current_org_id),
                db: Session = Depends(get_session), settings: Settings = Depends(get_settings)):
    load_agent(db, org_id, agent_id)
    try:
        build_embedder(settings)  # fail fast on missing configuration
    except EmbeddingError as exc:
        raise HTTPException(503, detail={"code": "embedding_not_configured", "message": str(exc)})
    payload = {"memory_ids": body.memory_ids, "reembed": body.reembed}
    key = f"embed-agent:{agent_id}:{embedding_model_id(settings)}:{body.reembed}:{datetime.now(timezone.utc).date()}:" + \
          hashlib.sha256(json.dumps(body.memory_ids or [], sort_keys=True).encode()).hexdigest()[:16]
    job, created = job_service.enqueue_job(db, org_id, "embed", key, agent_id=agent_id, payload=payload,
                                           max_attempts=settings.job_max_attempts)
    if created:
        dispatch(db, settings, job)
    return _job_out(job)


@router.get("/agents/{agent_id}/embeddings/status")
def embeddings_status(agent_id: str, org_id: str = Depends(current_org_id), db: Session = Depends(get_session),
                      settings: Settings = Depends(get_settings)):
    load_agent(db, org_id, agent_id)
    return embedding_status(db, org_id, agent_id, embedding_model_id(settings))


@router.post("/agents/{agent_id}/consolidate", status_code=202)
def consolidate(agent_id: str, org_id: str = Depends(current_org_id), db: Session = Depends(get_session),
                settings: Settings = Depends(get_settings)):
    load_agent(db, org_id, agent_id)
    key = f"consolidate:{agent_id}:{datetime.now(timezone.utc).strftime('%Y%m%d%H')}"
    job, created = job_service.enqueue_job(db, org_id, "consolidate", key, agent_id=agent_id,
                                           max_attempts=settings.job_max_attempts)
    if created:
        dispatch(db, settings, job)
    return _job_out(job)


@router.get("/agents/{agent_id}/jobs")
def list_agent_jobs(agent_id: str, org_id: str = Depends(current_org_id), db: Session = Depends(get_session),
                    status: str | None = None, limit: int = Query(50, ge=1, le=200)):
    load_agent(db, org_id, agent_id)
    stmt = select(ConsolidationJob).where(ConsolidationJob.organization_id == org_id, ConsolidationJob.agent_id == agent_id)
    if status:
        stmt = stmt.where(ConsolidationJob.status == status)
    rows = db.execute(stmt.order_by(ConsolidationJob.created_at.desc()).limit(limit)).scalars().all()
    return {"data": [_job_out(j) for j in rows]}


@router.get("/jobs/{job_id}")
def get_job(job_id: str, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    job = db.execute(select(ConsolidationJob).where(ConsolidationJob.id == job_id,
                                                    ConsolidationJob.organization_id == org_id)).scalar_one_or_none()
    if job is None:
        raise HTTPException(404, detail={"code": "job_not_found", "message": "Job not found."})
    return _job_out(job)


# ---- relationships ----------------------------------------------------------

@router.get("/agents/{agent_id}/relationships")
def list_relationships(
    agent_id: str,
    org_id: str = Depends(current_org_id),
    db: Session = Depends(get_session),
    relation_type: str | None = None,
    status: str | None = None,
    memory_id: str | None = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
):
    load_agent(db, org_id, agent_id)
    rows = relationships.list_relationships(db, org_id, agent_id, relation_type, status, memory_id, limit, offset)
    return {"data": [s.RelationshipOut.model_validate(r).model_dump(mode="json") for r in rows],
            "limit": limit, "offset": offset}


@router.post("/relationships/{relationship_id}/resolve")
def resolve(relationship_id: str, body: s.ResolveRequest, org_id: str = Depends(current_org_id),
            db: Session = Depends(get_session)):
    rel = db.execute(select(MemoryRelationship).where(MemoryRelationship.id == relationship_id,
                                                      MemoryRelationship.organization_id == org_id)).scalar_one_or_none()
    if rel is None:
        raise HTTPException(404, detail={"code": "relationship_not_found", "message": "Relationship not found."})
    rel = relationships.resolve_relationship(db, org_id, rel, body.action)
    return s.RelationshipOut.model_validate(rel).model_dump(mode="json")


# ---- timeline and usage -----------------------------------------------------

@router.get("/agents/{agent_id}/timeline")
def timeline(agent_id: str, org_id: str = Depends(current_org_id), db: Session = Depends(get_session),
             limit: int = Query(100, ge=1, le=500), since: datetime | None = None):
    load_agent(db, org_id, agent_id)
    stmt = select(SourceEvent).where(SourceEvent.agent_id == agent_id, SourceEvent.organization_id == org_id)
    if since:
        stmt = stmt.where(SourceEvent.occurred_at >= since)
    rows = db.execute(stmt.order_by(SourceEvent.occurred_at.asc()).limit(limit)).scalars().all()
    return {"data": [{"id": e.id, "type": e.event_type, "content": e.content, "occurred_at": e.occurred_at.isoformat()}
                     for e in rows]}


@router.get("/usage")
def usage(org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    """Counts only. Token and latency metering are not implemented yet."""
    def count(model):
        return db.scalar(select(func.count()).select_from(model).where(model.organization_id == org_id))
    return {"agents": count(Agent), "memory_events": count(SourceEvent), "memories": count(Memory),
            "relationships": count(MemoryRelationship)}
