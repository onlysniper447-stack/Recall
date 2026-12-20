from datetime import datetime, timezone

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from recall_api.models import Memory, MemoryRelationship, MemoryVersion
from recall_api.services.memory_store import audit, snapshot

RELATION_TYPES = {"related_to", "contradicts", "supersedes", "caused_by", "depends_on", "part_of", "mentioned_with"}
STATUSES = {"active", "needs_review", "dismissed", "resolved"}


def _now() -> datetime:
    return datetime.now(timezone.utc)


def add_relationship(
    db: Session,
    org_id: str,
    agent_id: str,
    source_id: str,
    target_id: str,
    relation_type: str,
    *,
    status: str = "active",
    confidence: float = 0.5,
    origin: str = "system",
    evidence_event_ids: list[str] | None = None,
) -> tuple[MemoryRelationship, bool]:
    """Create a relationship between two memories of the same agent. Returns (row, created).

    Identical triples are not duplicated; the existing row is returned instead.
    """
    if relation_type not in RELATION_TYPES:
        raise ValueError(f"Unknown relation type: {relation_type}")
    if source_id == target_id:
        raise ValueError("A memory cannot relate to itself")
    owned = db.execute(
        select(Memory.id).where(
            Memory.id.in_([source_id, target_id]), Memory.organization_id == org_id, Memory.agent_id == agent_id
        )
    ).scalars().all()
    if len(set(owned)) != 2:
        raise HTTPException(404, detail={"code": "memory_not_found", "message": "Both memories must exist in this agent."})
    existing = db.execute(
        select(MemoryRelationship).where(
            MemoryRelationship.source_memory_id == source_id,
            MemoryRelationship.target_memory_id == target_id,
            MemoryRelationship.relation_type == relation_type,
        )
    ).scalar_one_or_none()
    if existing is not None:
        return existing, False
    row = MemoryRelationship(
        organization_id=org_id,
        agent_id=agent_id,
        source_memory_id=source_id,
        target_memory_id=target_id,
        relation_type=relation_type,
        status=status,
        confidence=confidence,
        origin=origin,
        evidence_event_ids=evidence_event_ids or [],
    )
    db.add(row)
    db.flush()
    audit(db, org_id, "relationship.created", row.id)
    return row, True


def list_relationships(
    db: Session,
    org_id: str,
    agent_id: str,
    relation_type: str | None = None,
    status: str | None = None,
    memory_id: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> list[MemoryRelationship]:
    stmt = select(MemoryRelationship).where(
        MemoryRelationship.organization_id == org_id, MemoryRelationship.agent_id == agent_id
    )
    if relation_type:
        stmt = stmt.where(MemoryRelationship.relation_type == relation_type)
    if status:
        stmt = stmt.where(MemoryRelationship.status == status)
    if memory_id:
        stmt = stmt.where(
            (MemoryRelationship.source_memory_id == memory_id) | (MemoryRelationship.target_memory_id == memory_id)
        )
    stmt = stmt.order_by(MemoryRelationship.created_at.desc()).limit(limit).offset(offset)
    return list(db.execute(stmt).scalars().all())


def resolve_relationship(db: Session, org_id: str, rel: MemoryRelationship, action: str) -> MemoryRelationship:
    """Developer decision on a pending conflict. Nothing is deleted; history is preserved.

    confirm_supersede: source (newer) supersedes target (older). Target gets valid_until and a version snapshot.
    dismiss: the conflict is not real. The relationship is kept with status dismissed.
    """
    if rel.organization_id != org_id:
        raise HTTPException(404, detail={"code": "relationship_not_found", "message": "Relationship not found."})
    if action == "dismiss":
        rel.status = "dismissed"
    elif action == "confirm_supersede":
        if rel.relation_type != "contradicts":
            raise HTTPException(422, detail={"code": "invalid_action", "message": "Only contradicts relationships can be superseded."})
        target = db.get(Memory, rel.target_memory_id)
        source = db.get(Memory, rel.source_memory_id)
        if target is None or source is None:
            raise HTTPException(404, detail={"code": "memory_not_found", "message": "Memory not found."})
        db.add(_version(target))
        target.valid_until = _now()
        add_relationship(
            db, org_id, rel.agent_id, source.id, target.id, "supersedes",
            status="active", confidence=1.0, origin="developer",
            evidence_event_ids=rel.evidence_event_ids or [],
        )
        rel.status = "resolved"
    else:
        raise HTTPException(422, detail={"code": "invalid_action", "message": "action must be dismiss or confirm_supersede."})
    rel.updated_at = _now()
    audit(db, org_id, f"relationship.{action}", rel.id)
    db.commit()
    db.refresh(rel)
    return rel


def _version(mem: Memory) -> MemoryVersion:
    return MemoryVersion(memory_id=mem.id, snapshot=snapshot(mem))
