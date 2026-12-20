"""Consolidation pass: find duplicate memories and record them as related.

Nothing is deleted. Within each duplicate group the oldest memory is treated as canonical,
and the newer copies get a `related_to` relationship to it. Each pass writes an audit entry.
"""
from collections import defaultdict

from sqlalchemy import select
from sqlalchemy.orm import Session

from recall_api.models import Memory
from recall_api.services.memory_store import audit
from recall_api.services.relationships import add_relationship


def run_consolidation(db: Session, org_id: str, agent_id: str) -> dict:
    memories = db.execute(
        select(Memory).where(
            Memory.organization_id == org_id, Memory.agent_id == agent_id, Memory.status == "active"
        ).order_by(Memory.created_at.asc())
    ).scalars().all()
    groups: dict[str, list[Memory]] = defaultdict(list)
    for m in memories:
        if m.content_hash:
            groups[m.content_hash].append(m)

    duplicate_groups = [g for g in groups.values() if len(g) > 1]
    relationships_created = 0
    for group in duplicate_groups:
        canonical, *copies = group
        for copy in copies:
            _, created = add_relationship(
                db, org_id, agent_id, copy.id, canonical.id, "related_to",
                status="active", confidence=1.0, origin="system",
                evidence_event_ids=[e for e in (copy.source_event_id, canonical.source_event_id) if e],
            )
            relationships_created += int(created)
    summary = {
        "active_memories": len(memories),
        "duplicate_groups": len(duplicate_groups),
        "duplicate_memories": sum(len(g) - 1 for g in duplicate_groups),
        "relationships_created": relationships_created,
    }
    audit(db, org_id, "consolidation.completed", agent_id)
    db.commit()
    return summary
