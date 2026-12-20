"""Intelligence layer: content hashes, embeddings, relationships, consolidation jobs.

Existing memories are backfilled with content hashes in SQL. Source events and
memories are never modified beyond that new column. Downgrading drops only the
new tables and the new column.

Revision ID: 0002
Revises: 0001
"""
import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

UTC_TS = sa.DateTime(timezone=True)
EMBEDDING_DIM = 384  # must match recall_api.config.EMBEDDING_DIM


def upgrade() -> None:
    op.add_column("memories", sa.Column("content_hash", sa.String(64), nullable=True))
    # Same normalization as recall_api.services.dedupe.content_hash: lower-case, collapse whitespace, sha256.
    op.execute(
        """
        UPDATE memories
        SET content_hash = encode(
            sha256(convert_to(lower(regexp_replace(btrim(content), '\\s+', ' ', 'g')), 'UTF8')), 'hex')
        """
    )
    op.create_index("ix_memories_content_hash", "memories", ["agent_id", "content_hash"])

    op.create_table(
        "memory_embeddings",
        sa.Column("memory_id", sa.String(36), sa.ForeignKey("memories.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("organization_id", sa.String(36), sa.ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("agent_id", sa.String(36), sa.ForeignKey("agents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("model_id", sa.String(128), nullable=False),
        sa.Column("dimension", sa.Integer, nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=False),
        sa.Column("created_at", UTC_TS, nullable=False),
    )
    op.create_index("ix_memory_embeddings_organization_id", "memory_embeddings", ["organization_id"])
    op.create_index("ix_memory_embeddings_agent_id", "memory_embeddings", ["agent_id"])
    op.execute(
        "CREATE INDEX ix_memory_embeddings_hnsw ON memory_embeddings "
        "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)"
    )

    op.create_table(
        "memory_relationships",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("organization_id", sa.String(36), sa.ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("agent_id", sa.String(36), sa.ForeignKey("agents.id", ondelete="CASCADE"), nullable=False),
        sa.Column("source_memory_id", sa.String(36), sa.ForeignKey("memories.id", ondelete="CASCADE"), nullable=False),
        sa.Column("target_memory_id", sa.String(36), sa.ForeignKey("memories.id", ondelete="CASCADE"), nullable=False),
        sa.Column("relation_type", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("origin", sa.String(16), nullable=False),
        sa.Column("evidence_event_ids", sa.JSON, nullable=True),
        sa.Column("created_at", UTC_TS, nullable=False),
        sa.Column("updated_at", UTC_TS, nullable=False),
        sa.UniqueConstraint("source_memory_id", "target_memory_id", "relation_type", name="uq_relationship_triple"),
        sa.CheckConstraint("source_memory_id <> target_memory_id", name="ck_relationship_not_self"),
    )
    op.create_index("ix_memory_relationships_agent_id", "memory_relationships", ["agent_id"])
    op.create_index("ix_memory_relationships_organization_id", "memory_relationships", ["organization_id"])

    op.create_table(
        "consolidation_jobs",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("organization_id", sa.String(36), sa.ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False),
        sa.Column("agent_id", sa.String(36), sa.ForeignKey("agents.id", ondelete="CASCADE"), nullable=True),
        sa.Column("kind", sa.String(32), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("attempts", sa.Integer, nullable=False),
        sa.Column("max_attempts", sa.Integer, nullable=False),
        sa.Column("payload", sa.JSON, nullable=True),
        sa.Column("result", sa.JSON, nullable=True),
        sa.Column("last_error", sa.Text, nullable=True),
        sa.Column("idempotency_key", sa.String(200), nullable=False),
        sa.Column("created_at", UTC_TS, nullable=False),
        sa.Column("updated_at", UTC_TS, nullable=False),
        sa.UniqueConstraint("organization_id", "idempotency_key", name="uq_job_idempotency"),
    )
    op.create_index("ix_consolidation_jobs_organization_id", "consolidation_jobs", ["organization_id"])
    op.create_index("ix_consolidation_jobs_agent_status", "consolidation_jobs", ["agent_id", "status"])


def downgrade() -> None:
    op.drop_table("consolidation_jobs")
    op.drop_table("memory_relationships")
    op.drop_table("memory_embeddings")
    op.drop_index("ix_memories_content_hash", table_name="memories")
    op.drop_column("memories", "content_hash")
