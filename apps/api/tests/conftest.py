import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.pop("RECALL_SUBQ_API_KEY", None)

from recall_api import db as database  # noqa: E402
from recall_api.config import get_settings  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("RECALL_DATABASE_URL", f"sqlite:///{tmp_path/'t.db'}")
    get_settings.cache_clear()
    database.init_engine(f"sqlite:///{tmp_path/'t.db'}")
    database.create_schema()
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
