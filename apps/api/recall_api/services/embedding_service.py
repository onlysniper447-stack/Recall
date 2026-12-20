from dataclasses import dataclass

from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session

from recall_api.embeddings.base import EmbeddingProvider
from recall_api.models import Memory, MemoryEmbedding


@dataclass(frozen=True)
class EmbedResult:
    embedded: int
    skipped_current: int
    model_id: str


def embed_memories(
    db: Session,
    org_id: str,
    agent_id: str,
    provider: EmbeddingProvider,
    memory_ids: list[str] | None = None,
    reembed: bool = False,
    batch_size: int = 64,
) -> EmbedResult:
    """Embed active memories with `provider`. Committed batch by batch so progress survives failures.

    Without `reembed`, memories that already have a vector from this model are skipped.
    With `reembed`, existing vectors are replaced, which is how a model upgrade is applied.
    """
    stmt = select(Memory).where(
        Memory.organization_id == org_id, Memory.agent_id == agent_id, Memory.status == "active"
    )
    if memory_ids is not None:
        stmt = stmt.where(Memory.id.in_(memory_ids))
    memories = db.execute(stmt.order_by(Memory.created_at)).scalars().all()

    current = set(
        db.execute(
            select(MemoryEmbedding.memory_id).where(
                MemoryEmbedding.agent_id == agent_id, MemoryEmbedding.model_id == provider.model_id
            )
        ).scalars()
    )
    todo = memories if reembed else [m for m in memories if m.id not in current]
    skipped = len(memories) - len(todo)

    embedded = 0
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        vectors = provider.embed([m.content for m in batch])  # raises EmbeddingError; prior batches are kept
        for mem, vec in zip(batch, vectors, strict=True):
            row = db.get(MemoryEmbedding, mem.id)
            if row is None:
                row = MemoryEmbedding(memory_id=mem.id, organization_id=org_id, agent_id=agent_id)
                db.add(row)
            row.model_id = provider.model_id
            row.dimension = provider.dimension
            row.embedding = vec
        db.commit()
        embedded += len(batch)
    return EmbedResult(embedded=embedded, skipped_current=skipped, model_id=provider.model_id)


def embedding_status(db: Session, org_id: str, agent_id: str, model_id: str) -> dict:
    total = db.scalar(
        select(func.count()).select_from(Memory).where(
            Memory.organization_id == org_id, Memory.agent_id == agent_id, Memory.status == "active"
        )
    )
    by_model = dict(
        db.execute(
            select(MemoryEmbedding.model_id, func.count())
            .where(MemoryEmbedding.agent_id == agent_id)
            .group_by(MemoryEmbedding.model_id)
        ).all()
    )
    current = by_model.get(model_id, 0)
    return {
        "active_memories": total,
        "embedded_with_current_model": current,
        "missing": max(0, total - current),
        "current_model_id": model_id,
        "counts_by_model": by_model,
    }
