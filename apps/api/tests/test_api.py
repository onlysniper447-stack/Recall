from recall_api.security import hash_api_key


def test_api_key_is_hashed_at_rest(client, workspace):
    from recall_api import db as database
    from recall_api.models import ApiKey
    with database.SessionLocal() as s:
        row = s.query(ApiKey).filter_by(organization_id=workspace["org"]).one()
        assert row.key_hash == hash_api_key(workspace["key"])
        assert workspace["key"] not in row.key_hash


def test_requests_without_key_are_rejected(client):
    assert client.get("/v1/agents").status_code == 401
    assert client.get("/v1/agents", headers={"Authorization": "Bearer rcl_live_bogus"}).status_code == 401


def test_agent_create_and_list(client, workspace):
    r = client.post("/v1/agents", json={"name": "Research Agent"}, headers=workspace["h"])
    assert r.status_code == 201
    agent_id = r.json()["id"]
    listing = client.get("/v1/agents", headers=workspace["h"]).json()["data"]
    assert [a["id"] for a in listing] == [agent_id]


def test_memory_roundtrip_patch_and_soft_delete(client, workspace):
    h = workspace["h"]
    agent = client.post("/v1/agents", json={"name": "A"}, headers=h).json()
    mem = client.post("/v1/memories", json={"agent_id": agent["id"], "content": "The project selected PostgreSQL", "type": "decision"}, headers=h)
    assert mem.status_code == 201
    mid = mem.json()["id"]
    assert mem.json()["extraction_method"] == "developer_provided"
    assert client.get(f"/v1/memories/{mid}", headers=h).json()["content"].endswith("PostgreSQL")

    patched = client.patch(f"/v1/memories/{mid}", json={"importance": 0.9}, headers=h).json()
    assert patched["importance"] == 0.9

    assert client.delete(f"/v1/memories/{mid}", headers=h).status_code == 204
    after = client.get(f"/v1/memories/{mid}", headers=h).json()
    assert after["status"] == "archived" and after["valid_until"] is not None


def test_batch_ingestion_is_idempotent(client, workspace):
    h = workspace["h"]
    agent = client.post("/v1/agents", json={"name": "A"}, headers=h).json()
    items = [{"agent_id": agent["id"], "content": f"fact {i}", "external_id": f"evt-{i}"} for i in range(3)]
    first = client.post("/v1/memories/batch", json={"memories": items}, headers=h).json()
    assert len(first["created"]) == 3 and first["duplicates_skipped"] == 0
    second = client.post("/v1/memories/batch", json={"memories": items}, headers=h).json()
    assert second["duplicates_skipped"] == 3
    assert {m["id"] for m in second["created"]} == {m["id"] for m in first["created"]}
    assert client.get("/v1/usage", headers=h).json()["memory_events"] == 3


def test_recall_ranks_by_overlap_and_respects_as_of(client, workspace):
    h = workspace["h"]
    agent = client.post("/v1/agents", json={"name": "A"}, headers=h).json()
    aid = agent["id"]
    client.post("/v1/memories", json={"agent_id": aid, "content": "The user prefers PostgreSQL", "occurred_at": "2026-12-01T00:00:00Z"}, headers=h)
    client.post("/v1/memories", json={"agent_id": aid, "content": "The user selected Supabase for the project", "occurred_at": "2026-12-15T00:00:00Z"}, headers=h)
    hits = client.post("/v1/recall", json={"agent_id": aid, "query": "what did we select for the project"}, headers=h).json()["hits"]
    assert hits and "Supabase" in hits[0]["memory"]["content"]
    early = client.post("/v1/recall", json={"agent_id": aid, "query": "user project", "as_of": "2026-12-05T00:00:00Z"}, headers=h).json()["hits"]
    assert [x["memory"]["content"] for x in early] == ["The user prefers PostgreSQL"]


def test_agent_isolation_across_workspaces(client, workspace, other_workspace):
    a = client.post("/v1/agents", json={"name": "Mine"}, headers=workspace["h"]).json()
    mem = client.post("/v1/memories", json={"agent_id": a["id"], "content": "secret plan"}, headers=workspace["h"]).json()
    oh = other_workspace["h"]
    assert client.get(f"/v1/agents/{a['id']}", headers=oh).status_code == 404
    assert client.post("/v1/recall", json={"agent_id": a["id"], "query": "secret"}, headers=oh).status_code == 404
    assert client.get(f"/v1/memories/{mem['id']}", headers=oh).status_code == 404
    assert client.get(f"/v1/agents/{a['id']}/timeline", headers=oh).status_code == 404


def test_agent_isolation_between_agents_in_same_workspace(client, workspace):
    h = workspace["h"]
    a = client.post("/v1/agents", json={"name": "A"}, headers=h).json()["id"]
    b = client.post("/v1/agents", json={"name": "B"}, headers=h).json()["id"]
    mem = client.post("/v1/memories", json={"agent_id": a, "content": "agent A private note"}, headers=h).json()
    hits = client.post("/v1/recall", json={"agent_id": b, "query": "private note"}, headers=h).json()["hits"]
    assert hits == []
    assert client.get(f"/v1/memories/{mem['id']}", headers=h).status_code == 200


def test_reconstruct_without_savant_key_fails_honestly(client, workspace):
    h = workspace["h"]
    a = client.post("/v1/agents", json={"name": "A"}, headers=h).json()["id"]
    client.post("/v1/memories", json={"agent_id": a, "content": "decided PostgreSQL"}, headers=h)
    r = client.post("/v1/context/reconstruct", json={"agent_id": a, "query": "database history"}, headers=h)
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "provider_not_configured"
