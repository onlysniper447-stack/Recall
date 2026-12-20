"""Heuristic conflict detection between memories of one agent.

This service never rewrites or supersedes memories on its own. It creates `contradicts`
relationships in `needs_review` status for a developer to confirm or dismiss. The label
depends only on lexical overlap and decision verbs. LLM-based classification is not
implemented yet, so this will miss conflicts whose wording shares no subject terms.
"""
from dataclasses import dataclass
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from recall_api.models import Memory
from recall_api.services.relationships import add_relationship
from recall_api.services.text import raw_tokens, terms

CONFLICT_TYPES = {"fact", "decision", "preference"}
DECISION_WORDS = {
    "select", "selected", "selects", "choose", "chose", "chosen", "pick", "picked",
    "switch", "switched", "replace", "replaced", "adopt", "adopted", "use", "using",
    "migrate", "migrated", "move", "moved", "instead",
}
MIN_SHARED_RATIO = 0.5


@dataclass(frozen=True)
class PairLabel:
    label: str  # unrelated | additional_detail | possible_change | possible_contradiction
    shared: frozenset
    only_a: frozenset
    only_b: frozenset


def classify_pair(a_text: str, b_text: str) -> PairLabel:
    a, b = terms(a_text), terms(b_text)
    shared = a & b
    smaller = min(len(a), len(b))
    if smaller == 0 or len(shared) / smaller < MIN_SHARED_RATIO:
        return PairLabel("unrelated", frozenset(shared), frozenset(a - b), frozenset(b - a))
    only_a, only_b = a - b, b - a
    if not only_a or not only_b:
        label = "additional_detail"  # one statement is a subset of the other
    elif DECISION_WORDS & set(raw_tokens(a_text) + raw_tokens(b_text)):
        label = "possible_change"
    else:
        label = "possible_contradiction"
    return PairLabel(label, frozenset(shared), frozenset(only_a), frozenset(only_b))


def _event_time(m: Memory) -> datetime:
    t = m.valid_from
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def detect_for_memory(db: Session, org_id: str, agent_id: str, memory: Memory, limit: int = 200) -> list[str]:
    """Compare `memory` against recent active memories of the same agent. Returns created relationship IDs."""
    if memory.type not in CONFLICT_TYPES:
        return []
    others = db.execute(
        select(Memory).where(
            Memory.organization_id == org_id, Memory.agent_id == agent_id, Memory.status == "active",
            Memory.type.in_(CONFLICT_TYPES), Memory.id != memory.id,
        ).order_by(Memory.created_at.desc()).limit(limit)
    ).scalars().all()
    created: list[str] = []
    for other in others:
        result = classify_pair(memory.content, other.content)
        if result.label not in ("possible_change", "possible_contradiction"):
            continue
        # The newer memory is the source. The older one is the target.
        newer, older = (memory, other) if _event_time(memory) >= _event_time(other) else (other, memory)
        evidence = [e for e in (newer.source_event_id, older.source_event_id) if e]
        rel, was_created = add_relationship(
            db, org_id, agent_id, newer.id, older.id, "contradicts",
            status="needs_review",
            confidence=0.5 if result.label == "possible_change" else 0.6,
            origin="system",
            evidence_event_ids=evidence,
        )
        if was_created:
            created.append(rel.id)
    db.commit()
    return created
