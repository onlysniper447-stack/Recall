import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

API_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(API_ROOT))

# Live credentials are captured here, then removed from the environment so that ordinary tests
# can never accidentally call a real provider. Live tests read these constants explicitly.
LIVE_SUBQ_KEY = os.environ.pop("RECALL_SUBQ_API_KEY", None)
LIVE_EMBEDDING_KEY = os.environ.pop("RECALL_EMBEDDING_API_KEY", None)
LIVE_REDIS_URL = os.environ.pop("RECALL_REDIS_URL", None)

TEST_URL = os.environ.get(
    "RECALL_TEST_DATABASE_URL", "postgresql+psycopg://recall:recall@localhost:5432/recall_test"
)
assert TEST_URL.rsplit("/", 1)[-1].endswith("_test"), "The test database name must end with _test"
os.environ["RECALL_DATABASE_URL"] = TEST_URL

from recall_api import db as database  # noqa: E402
from recall_api.config import get_settings  # noqa: E402
from recall_api.migrate import upgrade  # noqa: E402


def reset_public_schema(url: str) -> None:
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    engine.dispose()


@pytest.fixture(scope="session", autouse=True)
def migrated_database():
    """The schema is built only through Alembic, the same path production uses."""
    reset_public_schema(TEST_URL)
    upgrade(TEST_URL, "head")
    database.init_engine(TEST_URL)
    yield


@pytest.fixture(autouse=True)
def clean_tables():
    yield
    from recall_api.models import Base
    tables = ", ".join(t.name for t in Base.metadata.sorted_tables)
    with database.engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {tables} RESTART IDENTITY CASCADE"))


@pytest.fixture()
def client():
    get_settings.cache_clear()
    from recall_api.main import app
    with TestClient(app) as c:
        yield c
    get_settings.cache_clear()


@pytest.fixture()
def workspace(client):
    r = client.post("/v1/workspaces", json={"name": "Acme"})
    assert r.status_code == 201
    body = r.json()
    return {"org": body["organization_id"], "key": body["api_key"], "h": {"Authorization": f"Bearer {body['api_key']}"}}


@pytest.fixture()
def other_workspace(client):
    r = client.post("/v1/workspaces", json={"name": "Globex"})
    body = r.json()
    return {"org": body["organization_id"], "h": {"Authorization": f"Bearer {body['api_key']}"}}


@pytest.fixture()
def agent_id(client, workspace):
    return client.post("/v1/agents", json={"name": "A"}, headers=workspace["h"]).json()["id"]
