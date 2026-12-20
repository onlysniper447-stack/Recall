"""Hybrid memory retrieval.

Relevance = semantic similarity (when an embedding provider is configured and vectors exist),
combined with keyword overlap and exact phrase matches. Quality (importance, confidence) and
recency adjust the score. Superseded or unverified memories are penalized after relevance, so a
high vector similarity alone can never lift an outdated memory above a current verified one.
Every signal is returned in `breakdown`.
"""
from dataclasses import dataclass, field
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from recall_api.embeddings.base import EmbeddingProvider
from recall_api.models import Memory, MemoryEmbedding, MemoryRelationship
from recall_api.services.dedupe import content_hash, normalize
from recall_api.services.text import terms

CANDIDATE_CAP = 5000
SEMANTIC_GATE = 0.45  # cosine similarity needed to qualify without any keyword overlap
RECENCY_HALF_LIFE_DAYS = 180.0
SUPERSEDED_MULTIPLIER = 0.35
PENDING_CONFLICT_MULTIPLIER = 0.75
UNVERIFIED_MULTIPLIER = 0.8


@dataclass
class ScoredMemory:
    memory: Memory
    score: float
    breakdown: dict = field(default_factory=dict)


@dataclass
class RecallResult:
    hits: list[ScoredMemory]
    candidates_considered: int
    truncated: bool
    semantic_used: bool
    embedder: str | None


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _superseded_ids(db: Session, agent_id: str) -> set[str]:
    return set(
        db.execute(
            select(MemoryRelationship.target_memory_id).where(
                MemoryRelationship.agent_id == agent_id,
                MemoryRelationship.relation_type == "supersedes",
                MemoryRelationship.status == "active",
            )
        ).scalars()
    )


def _pending_conflict_ids(db: Session, agent_id: str) -> set[str]:
    rows = db.execute(
        select(MemoryRelationship.source_memory_id, MemoryRelationship.target_memory_id).where(
            MemoryRelationship.agent_id == agent_id,
            MemoryRelationship.relation_type == "contradicts",
            MemoryRelationship.status == "needs_review",
        )
    ).all()
    return {x for pair in rows for x in pair}


def _semantic_scores(db: Session, memory_ids: list[str], query_vec: list[float], model_id: str) -> dict[str, float]:
    if not memory_ids:
        return {}
    distance = MemoryEmbedding.embedding.cosine_distance(query_vec).label("distance")
    rows = db.execute(
        select(MemoryEmbedding.memory_id, distance).where(
            MemoryEmbedding.memory_id.in_(memory_ids), MemoryEmbedding.model_id == model_id
        )
    ).all()
    return {mid: max(0.0, 1.0 - float(d)) for mid, d in rows}


def hybrid_recall(
    db: Session,
    org_id: str,
    agent_id: str,
    query: str,
    limit: int = 10,
    as_of: datetime | None = None,
    memory_types: list[str] | None = None,
    min_confidence: float = 0.0,
    embedder: EmbeddingProvider | None = None,
    now: datetime | None = None,
) -> RecallResult:
    now = _aware(now or datetime.now(timezone.utc))
    stmt = select(Memory).where(
        Memory.organization_id == org_id, Memory.agent_id == agent_id, Memory.status == "active",
        Memory.confidence >= min_confidence,
    )
    if memory_types:
        stmt = stmt.where(Memory.type.in_(memory_types))
    if as_of is not None:
        stmt = stmt.where(Memory.valid_from <= as_of)
        stmt = stmt.where((Memory.valid_until.is_(None)) | (Memory.valid_until > as_of))
    stmt = stmt.order_by(Memory.created_at.desc()).limit(CANDIDATE_CAP + 1)
    rows = db.execute(stmt).scalars().all()
    truncated = len(rows) > CANDIDATE_CAP
    candidates = rows[:CANDIDATE_CAP]

    use_semantic = embedder is not None and not embedder.lexical_only
    sem: dict[str, float] = {}
    if embedder is not None:
        qvec = embedder.embed([query])[0]
        # Semantic scores only come from vectors made by this same model.
        sem = _semantic_scores(db, [m.id for m in candidates], qvec, embedder.model_id)
    superseded = _superseded_ids(db, agent_id) if as_of is None else set()
    pending = _pending_conflict_ids(db, agent_id) if as_of is None else set()

    q_terms = terms(query)
    q_norm = normalize(query)
    scored: list[ScoredMemory] = []
    for m in candidates:
        m_terms = terms(m.content)
        kw = len(q_terms & m_terms) / len(q_terms) if q_terms else 0.0
        exact = 1.0 if len(q_norm) >= 3 and q_norm in normalize(m.content) else 0.0
        s = sem.get(m.id)
        if s is not None and use_semantic:
            if kw == 0.0 and exact == 0.0 and s < SEMANTIC_GATE:
                continue
            relevance = 0.55 * s + 0.35 * kw + 0.10 * exact
        else:
            if kw == 0.0 and exact == 0.0:
                continue
            relevance = 0.8 * kw + 0.2 * exact

        verified = bool(m.metadata_.get("verified", True))
        importance = m.importance
        quality = 0.5 * importance + 0.5 * m.confidence
        age_days = max(0.0, (now - _aware(m.valid_from)).total_seconds() / 86400.0)
        recency = 0.5 ** (age_days / RECENCY_HALF_LIFE_DAYS)

        currency = 1.0
        if m.id in superseded:
            currency *= SUPERSEDED_MULTIPLIER
        if m.id in pending:
            currency *= PENDING_CONFLICT_MULTIPLIER
        if not verified:
            currency *= UNVERIFIED_MULTIPLIER

        final = relevance * (0.7 + 0.3 * quality) * (0.8 + 0.2 * recency) * currency
        if final <= 0:
            continue
        scored.append(
            ScoredMemory(
                memory=m,
                score=round(final, 6),
                breakdown={
                    "semantic": round(s, 4) if s is not None and use_semantic else None,
                    "keyword": round(kw, 4),
                    "exact_phrase": bool(exact),
                    "relevance": round(relevance, 4),
                    "importance": importance,
                    "confidence": m.confidence,
                    "recency": round(recency, 4),
                    "superseded": m.id in superseded,
                    "pending_conflict": m.id in pending,
                    "verified": verified,
                    "currency_multiplier": round(currency, 4),
                },
            )
        )

    scored.sort(key=lambda h: h.score, reverse=True)
    # Deduplicate: keep the highest-scoring memory per normalized content.
    seen: set[str] = set()
    unique: list[ScoredMemory] = []
    for h in scored:
        key = content_hash(h.memory.content)
        if key in seen:
            continue
        seen.add(key)
        unique.append(h)

    return RecallResult(
        hits=unique[:limit],
        candidates_considered=len(candidates),
        truncated=truncated,
        semantic_used=use_semantic,
        embedder=embedder.name if embedder is not None else None,
    )
