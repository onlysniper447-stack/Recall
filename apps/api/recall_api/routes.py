from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from recall_api import schemas as s
from recall_api.config import Settings, get_settings
from recall_api.db import get_session
from recall_api.models import Agent, ApiKey, Memory, Organization, SourceEvent
from recall_api.providers.base import LLMProvider, ProviderNotConfigured
from recall_api.providers.subq import SubQSavantProvider
from recall_api.security import generate_api_key
from recall_api.services import memory_store, reconstruction, retrieval
from recall_api.services.access import current_org_id, load_agent

router = APIRouter(prefix="/v1")


def get_provider(settings: Settings = Depends(get_settings)) -> LLMProvider:
    return SubQSavantProvider(settings)  # raises ProviderNotConfigured when no key is set


# ---- workspaces -------------------------------------------------------------

@router.post("/workspaces", response_model=s.WorkspaceOut, status_code=201)
def create_workspace(body: s.WorkspaceCreate, db: Session = Depends(get_session)):
    org = Organization(name=body.name)
    db.add(org)
    db.flush()
    plaintext, key_hash, prefix = generate_api_key()
    db.add(ApiKey(organization_id=org.id, key_hash=key_hash, prefix=prefix))
    db.commit()
    return s.WorkspaceOut(organization_id=org.id, api_key=plaintext, key_prefix=prefix)


# ---- agents -----------------------------------------------------------------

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
    return {"data": [s.AgentOut.model_validate(a).model_dump(mode="json") for a in rows],
            "limit": limit, "offset": offset}


@router.get("/agents/{agent_id}", response_model=s.AgentOut)
def get_agent(agent_id: str, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    agent = db.execute(select(Agent).where(Agent.id == agent_id, Agent.organization_id == org_id)).scalar_one_or_none()
    if agent is None:
        raise HTTPException(404, detail={"code": "agent_not_found", "message": "Agent not found."})
    return agent


# ---- memories ---------------------------------------------------------------

@router.post("/memories", response_model=s.MemoryOut, status_code=201)
def create_memory(body: s.MemoryCreate, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    load_agent(db, org_id, body.agent_id)
    created, _ = memory_store.create_memories(db, org_id, body.agent_id, [body])
    return created[0]


@router.post("/memories/batch", response_model=s.BatchResult, status_code=201)
def create_memories_batch(body: s.MemoryBatch, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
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
    return s.BatchResult(created=created, duplicates_skipped=duplicates)


def _memory_or_404(db: Session, org_id: str, memory_id: str) -> Memory:
    mem = db.execute(select(Memory).where(Memory.id == memory_id, Memory.organization_id == org_id)).scalar_one_or_none()
    if mem is None:
        raise HTTPException(404, detail={"code": "memory_not_found", "message": "Memory not found."})
    return mem


@router.get("/memories/{memory_id}", response_model=s.MemoryOut)
def get_memory(memory_id: str, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    return _memory_or_404(db, org_id, memory_id)


@router.patch("/memories/{memory_id}", response_model=s.MemoryOut)
def patch_memory(memory_id: str, body: s.MemoryPatch, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    mem = _memory_or_404(db, org_id, memory_id)
    return memory_store.patch_memory(db, org_id, mem, body)


@router.delete("/memories/{memory_id}", status_code=204)
def delete_memory(memory_id: str, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    """Soft delete: archives the memory. Source events and versions are retained."""
    mem = _memory_or_404(db, org_id, memory_id)
    memory_store.archive_memory(db, org_id, mem)


# ---- retrieval --------------------------------------------------------------

@router.post("/recall", response_model=s.RecallResponse)
def recall(body: s.RecallRequest, org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    load_agent(db, org_id, body.agent_id)
    pairs = retrieval.fast_recall(db, org_id, body.agent_id, body.query, body.limit, body.as_of)
    return s.RecallResponse(hits=[s.RecallHit(memory=m, score=sc) for m, sc in pairs])


@router.post("/context/reconstruct", response_model=s.ReconstructResponse)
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


@router.get("/agents/{agent_id}/timeline")
def timeline(
    agent_id: str,
    org_id: str = Depends(current_org_id),
    db: Session = Depends(get_session),
    limit: int = Query(100, ge=1, le=500),
    since: datetime | None = None,
):
    load_agent(db, org_id, agent_id)
    stmt = select(SourceEvent).where(SourceEvent.agent_id == agent_id, SourceEvent.organization_id == org_id)
    if since:
        stmt = stmt.where(SourceEvent.occurred_at >= since)
    rows = db.execute(stmt.order_by(SourceEvent.occurred_at.asc()).limit(limit)).scalars().all()
    return {"data": [
        {"id": e.id, "type": e.event_type, "content": e.content, "occurred_at": e.occurred_at.isoformat()}
        for e in rows
    ]}


@router.get("/usage")
def usage(org_id: str = Depends(current_org_id), db: Session = Depends(get_session)):
    """Counts only. Token and latency metering are not implemented yet."""
    count = lambda model: db.scalar(select(func.count()).select_from(model).where(model.organization_id == org_id))
    return {"agents": count(Agent), "memory_events": count(SourceEvent), "memories": count(Memory)}
