"""Migration tests run against PostgreSQL. Each leaves the database at head."""
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, text

from recall_api.config import EMBEDDING_DIM
from recall_api.migrate import downgrade, upgrade
from recall_api.services.dedupe import content_hash

from conftest import TEST_URL, reset_public_schema


def test_models_match_migrations_at_head():
    """If this fails, a model changed without a matching migration."""
    from recall_api.models import Base
    engine = create_engine(TEST_URL)
    with engine.connect() as conn:
        diffs = compare_metadata(MigrationContext.configure(conn), Base.metadata)
    engine.dispose()
    # The HNSW index is created with raw SQL in migration 0002 and intentionally has no model declaration.
    relevant = [d for d in diffs if not (isinstance(d, tuple) and "hnsw" in str(d))]
    assert relevant == [], relevant


def test_upgrade_downgrade_upgrade_preserves_existing_data():
    try:
        _run_upgrade_downgrade_cycle()
    finally:
        upgrade(TEST_URL, "head")  # never leave the database below head for other tests


def _run_upgrade_downgrade_cycle():
    reset_public_schema(TEST_URL)
    upgrade(TEST_URL, "0001")
    engine = create_engine(TEST_URL)
    with engine.begin() as c:
        c.execute(text("INSERT INTO organizations (id, name, created_at) VALUES ('org1','Acme', now())"))
        c.execute(text("INSERT INTO agents (id, organization_id, name, status, created_at) VALUES ('ag1','org1','A','active', now())"))
        c.execute(text("INSERT INTO memory_events (id, organization_id, agent_id, external_id, event_type, content, occurred_at, recorded_at, metadata) "
                       "VALUES ('ev1','org1','ag1','x','developer_fact','The  Project selected PostgreSQL', now(), now(), '{}')"))
        c.execute(text("INSERT INTO memories (id, organization_id, agent_id, source_event_id, type, content, confidence, importance, valid_from, status, extraction_method, metadata, created_at, updated_at) "
                       "VALUES ('m1','org1','ag1','ev1','decision','The  Project selected PostgreSQL',1,0.5, now(),'active','developer_provided', '{}', now(), now())"))
    upgrade(TEST_URL, "head")
    with engine.connect() as c:
        row = c.execute(text("SELECT content, content_hash FROM memories WHERE id='m1'")).one()
        assert row.content == "The  Project selected PostgreSQL"  # content untouched
        assert row.content_hash == content_hash("The  Project selected PostgreSQL")  # backfill matches Python
        assert c.execute(text("SELECT count(*) FROM memory_events")).scalar() == 1

    downgrade(TEST_URL, "0001")
    with engine.connect() as c:
        assert c.execute(text("SELECT count(*) FROM memories")).scalar() == 1
        tables = {r[0] for r in c.execute(text("SELECT table_name FROM information_schema.tables WHERE table_schema='public'"))}
        assert "memory_embeddings" not in tables and "memory_relationships" not in tables
    upgrade(TEST_URL, "head")
    engine.dispose()


def test_embedding_column_has_configured_dimension(migrated_database):
    engine = create_engine(TEST_URL)
    with engine.connect() as c:
        dim = c.execute(text(
            "SELECT atttypmod FROM pg_attribute WHERE attrelid = 'memory_embeddings'::regclass AND attname = 'embedding'"
        )).scalar()
    engine.dispose()
    assert dim == EMBEDDING_DIM
