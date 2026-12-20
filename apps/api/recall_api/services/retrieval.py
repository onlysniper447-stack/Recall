import re
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from recall_api.models import Memory

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "of", "to", "is", "are", "was", "what", "which", "did", "do", "we", "our", "for", "on", "in", "and", "or", "it", "that", "this", "be", "by", "with"}


def _stem(token: str) -> str:
    # Light suffix folding only ("selected"/"select", "decisions"/"decision").
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def terms(text: str) -> set[str]:
    return {_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP and len(t) > 1}


def score(query_terms: set[str], content: str, importance: float) -> float:
    if not query_terms:
        return 0.0
    overlap = len(query_terms & terms(content))
    if overlap == 0:
        return 0.0
    return round(overlap / len(query_terms) + 0.1 * importance, 4)


def fast_recall(
    db: Session, org_id: str, agent_id: str, query: str, limit: int, as_of: datetime | None
) -> list[tuple[Memory, float]]:
    """Keyword-overlap ranking with temporal filtering. Embeddings are not implemented yet."""
    stmt = select(Memory).where(
        Memory.organization_id == org_id, Memory.agent_id == agent_id, Memory.status == "active"
    )
    if as_of is not None:
        stmt = stmt.where(Memory.valid_from <= as_of)
        stmt = stmt.where((Memory.valid_until.is_(None)) | (Memory.valid_until > as_of))
    rows = db.execute(stmt).scalars().all()
    q = terms(query)
    scored = [(m, score(q, m.content, m.importance)) for m in rows]
    scored = [pair for pair in scored if pair[1] > 0]
    scored.sort(key=lambda p: (p[1], p[0].created_at), reverse=True)
    return scored[:limit]
