from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from recall_api.models import AuditLog, Memory, MemoryVersion, SourceEvent
from recall_api.schemas import MemoryCreate, MemoryPatch


def _now() -> datetime:
    return datetime.now(timezone.utc)


def snapshot(m: Memory) -> dict:
    return {
        "content": m.content,
        "type": m.type,
        "status": m.status,
        "importance": m.importance,
        "confidence": m.confidence,
        "updated_at": m.updated_at.isoformat() if m.updated_at else None,
    }


def audit(db: Session, org_id: str, action: str, target_id: str | None) -> None:
    db.add(AuditLog(organization_id=org_id, action=action, target_id=target_id))


def create_memories(
    db: Session, org_id: str, agent_id: str, items: list[MemoryCreate]
) -> tuple[list[Memory], int]:
    """Store each accepted item as an immutable source event plus a derived memory.

    Idempotent on (agent_id, external_id): a replayed item returns the original memory
    and is counted as a duplicate instead of being stored twice.
    """
    created: list[Memory] = []
    duplicates = 0
    for item in items:
        if item.external_id:
            existing = db.execute(
                select(SourceEvent).where(
                    SourceEvent.agent_id == agent_id, SourceEvent.external_id == item.external_id
                )
            ).scalar_one_or_none()
            if existing is not None:
                duplicates += 1
                mem = db.execute(
                    select(Memory).where(Memory.source_event_id == existing.id)
                ).scalar_one_or_none()
                if mem is not None:
                    created.append(mem)
                continue
        event = SourceEvent(
            organization_id=org_id,
            agent_id=agent_id,
            external_id=item.external_id,
            event_type="developer_fact",
            content=item.content,
            occurred_at=item.occurred_at or _now(),
            metadata_=item.metadata,
        )
        db.add(event)
        db.flush()
        mem = Memory(
            organization_id=org_id,
            agent_id=agent_id,
            source_event_id=event.id,
            type=item.type,
            content=item.content,
            confidence=item.confidence,
            importance=item.importance,
            valid_from=event.occurred_at,
            extraction_method="developer_provided",
            metadata_=item.metadata,
        )
        db.add(mem)
        db.flush()
        audit(db, org_id, "memory.created", mem.id)
        created.append(mem)
    db.commit()
    return created, duplicates


def get_memory(db: Session, org_id: str, agent_id: str, memory_id: str) -> Memory | None:
    return db.execute(
        select(Memory).where(
            Memory.id == memory_id, Memory.organization_id == org_id, Memory.agent_id == agent_id
        )
    ).scalar_one_or_none()


def patch_memory(db: Session, org_id: str, mem: Memory, patch: MemoryPatch) -> Memory:
    # Keep the prior state before any mutation so history is never destroyed.
    db.add(MemoryVersion(memory_id=mem.id, snapshot=snapshot(mem)))
    data = patch.model_dump(exclude_unset=True)
    for key, value in data.items():
        setattr(mem, key, value)
    if "status" in data and data["status"] == "archived":
        mem.valid_until = _now()
    audit(db, org_id, "memory.updated", mem.id)
    db.commit()
    db.refresh(mem)
    return mem


def archive_memory(db: Session, org_id: str, mem: Memory) -> None:
    """Soft delete. Source events and version history are retained."""
    db.add(MemoryVersion(memory_id=mem.id, snapshot=snapshot(mem)))
    mem.status = "archived"
    mem.valid_until = _now()
    audit(db, org_id, "memory.archived", mem.id)
    db.commit()
