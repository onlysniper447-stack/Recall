from recall_api.security import hash_api_key


def test_api_key_is_hashed_at_rest(workspace):
    from recall_api import db as database
    from recall_api.models import ApiKey
    from sqlalchemy.orm import Session
    with Session(database.engine) as s:
        row = s.query(ApiKey).filter_by(organization_id=workspace["org"]).one()
        assert row.key_hash == hash_api_key(workspace["key"])
        assert workspace["key"] not in row.key_hash


def test_requests_without_key_are_rejected(client):
    assert client.get("/v1/agents").status_code == 401
    assert client.get("/v1/agents", headers={"Authorization": "Bearer rcl_live_bogus"}).status_code == 401


def test_agent_create_and_list(client, workspace):
    r = client.post("/v1/agents", json={"name": "Research Agent"}, headers=workspace["h"])
    assert r.status_code == 201
    listing = client.get("/v1/agents", headers=workspace["h"]).json()["data"]
    assert [a["id"] for a in listing] == [r.json()["id"]]


def test_memory_roundtrip_patch_versions_and_soft_delete(client, workspace, agent_id):
    h = workspace["h"]
    mem = client.post("/v1/memories", json={"agent_id": agent_id, "content": "The project selected PostgreSQL", "type": "decision"}, headers=h)
    assert mem.status_code == 201
    mid = mem.json()["id"]
    assert mem.json()["extraction_method"] == "developer_provided"

    client.patch(f"/v1/memories/{mid}", json={"importance": 0.9}, headers=h)
    versions = client.get(f"/v1/memories/{mid}/versions", headers=h).json()["data"]
    assert len(versions) == 1 and versions[0]["snapshot"]["importance"] == 0.5  # prior state kept

    assert client.delete(f"/v1/memories/{mid}", headers=h).status_code == 204
    after = client.get(f"/v1/memories/{mid}", headers=h).json()
    assert after["status"] == "archived" and after["valid_until"] is not None


def test_batch_ingestion_is_idempotent(client, workspace, agent_id):
    h = workspace["h"]
    items = [{"agent_id": agent_id, "content": f"fact {i}", "external_id": f"evt-{i}"} for i in range(3)]
    first = client.post("/v1/memories/batch", json={"memories": items}, headers=h).json()
    assert len(first["created"]) == 3 and first["duplicates_skipped"] == 0
    second = client.post("/v1/memories/batch", json={"memories": items}, headers=h).json()
    assert second["duplicates_skipped"] == 3
    assert {m["id"] for m in second["created"]} == {m["id"] for m in first["created"]}
    assert client.get("/v1/usage", headers=h).json()["memory_events"] == 3


def test_recall_finds_by_keyword_and_respects_as_of(client, workspace, agent_id):
    h = workspace["h"]
    client.post("/v1/memories", json={"agent_id": agent_id, "content": "The user prefers PostgreSQL", "occurred_at": "2026-12-01T00:00:00Z"}, headers=h)
    client.post("/v1/memories", json={"agent_id": agent_id, "content": "The user selected Supabase for the project", "occurred_at": "2026-12-15T00:00:00Z"}, headers=h)
    body = client.post("/v1/recall", json={"agent_id": agent_id, "query": "what did we select for the project"}, headers=h).json()
    assert body["hits"] and "Supabase" in body["hits"][0]["memory"]["content"]
    assert set(body["hits"][0]["breakdown"]) >= {"keyword", "recency", "currency_multiplier"}
    early = client.post("/v1/recall", json={"agent_id": agent_id, "query": "PostgreSQL Supabase", "as_of": "2026-12-05T00:00:00Z"}, headers=h).json()["hits"]
    assert [x["memory"]["content"] for x in early] == ["The user prefers PostgreSQL"]


def test_agent_isolation_across_workspaces(client, workspace, other_workspace, agent_id):
    mem = client.post("/v1/memories", json={"agent_id": agent_id, "content": "secret plan"}, headers=workspace["h"]).json()
    oh = other_workspace["h"]
    assert client.get(f"/v1/agents/{agent_id}", headers=oh).status_code == 404
    assert client.post("/v1/recall", json={"agent_id": agent_id, "query": "secret"}, headers=oh).status_code == 404
    assert client.get(f"/v1/memories/{mem['id']}", headers=oh).status_code == 404
    assert client.get(f"/v1/agents/{agent_id}/timeline", headers=oh).status_code == 404
    assert client.get(f"/v1/agents/{agent_id}/relationships", headers=oh).status_code == 404
    assert client.get(f"/v1/agents/{agent_id}/jobs", headers=oh).status_code == 404


def test_agent_isolation_between_agents_in_same_workspace(client, workspace):
    h = workspace["h"]
    a = client.post("/v1/agents", json={"name": "A"}, headers=h).json()["id"]
    b = client.post("/v1/agents", json={"name": "B"}, headers=h).json()["id"]
    mem = client.post("/v1/memories", json={"agent_id": a, "content": "agent A private note"}, headers=h).json()
    assert client.post("/v1/recall", json={"agent_id": b, "query": "private note"}, headers=h).json()["hits"] == []
    assert client.get(f"/v1/memories/{mem['id']}", headers=h).status_code == 200


def test_reconstruct_without_savant_key_fails_honestly(client, workspace, agent_id):
    h = workspace["h"]
    client.post("/v1/memories", json={"agent_id": agent_id, "content": "decided PostgreSQL"}, headers=h)
    r = client.post("/v1/context/reconstruct", json={"agent_id": agent_id, "query": "database history"}, headers=h)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "provider_not_configured"


def test_extract_endpoint_refuses_without_savant_key(client, workspace, agent_id):
    r = client.post(f"/v1/agents/{agent_id}/extract", json={}, headers=workspace["h"])
    assert r.status_code == 503
