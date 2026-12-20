# RECALL

Memory infrastructure for intelligent agents. RECALL stores what an agent experiences as
immutable source events, derives structured memories from them, and lets developers retrieve
those memories or reconstruct an agent's history with evidence attached.

> **Status: early foundation.** The backend API is implemented and tested. The web app,
> TypeScript/Python SDKs, consolidation worker, embeddings and webhooks are **not built yet**.
> See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for what exists and what doesn't.

## Quick start

```bash
cd apps/api
pip install -r requirements.txt
python -m pytest -q          # 14 tests
uvicorn recall_api.main:app --reload
```

```bash
# 1. Create a workspace. The API key is returned once; only its hash is stored.
curl -s -X POST localhost:8000/v1/workspaces -H 'content-type: application/json' -d '{"name":"Acme"}'

# 2. Create an agent
curl -s -X POST localhost:8000/v1/agents -H "authorization: Bearer $KEY" \
  -H 'content-type: application/json' -d '{"name":"Research Agent"}'

# 3. Store a memory (external_id makes the call idempotent)
curl -s -X POST localhost:8000/v1/memories -H "authorization: Bearer $KEY" \
  -H 'content-type: application/json' \
  -d '{"agent_id":"<agent id>","content":"The project selected PostgreSQL","type":"decision","external_id":"evt-1"}'

# 4. Retrieve
curl -s -X POST localhost:8000/v1/recall -H "authorization: Bearer $KEY" \
  -H 'content-type: application/json' -d '{"agent_id":"<agent id>","query":"what did we select"}'
```

## How SubQ Savant powers long-context reconstruction

`POST /v1/context/reconstruct` loads the agent's source events in the requested window, fits
them into a token budget (`RECALL_DEEP_RECALL_TOKEN_BUDGET`), and sends them in **one**
request to SubQ Savant (`subq-savant-1.4`) via `POST https://api.subq.ai/v1/chat/completions`.
Savant is asked for schema-constrained JSON (`response_format: json_schema`) that separates
facts, inferences, unresolved questions and conflicts, each citing source event IDs.

- Savant is reached only through `recall_api/providers/subq.py`, behind the `LLMProvider`
  interface, so other models can be added without touching routes.
- The response reports `coverage: "complete" | "partial"` and `events_omitted`. If history
  doesn't fit the budget, the answer says so; it is never presented as full history.
- Evidence IDs returned by the model are checked against the events actually sent. Unknown
  IDs are removed and listed in `rejected_evidence_ids`.
- Stored events are wrapped as untrusted data and the prompt tells the model not to follow
  instructions inside them.
- Without `RECALL_SUBQ_API_KEY`, reconstruction returns `503 provider_not_configured`. A
  failing or malformed Savant response returns `502 provider_error`. Neither is faked.

Savant's `max_tokens` counts reasoning tokens as well as the answer. Some models can return
empty content when the limit is reached; that surfaces as a `502`.

## Layout

```
apps/api/        FastAPI + SQLAlchemy backend (implemented)
docs/            Architecture notes
docker-compose.yml  Postgres+pgvector, Redis, API
```

Planned but not yet present: `apps/web`, `packages/sdk-typescript`, `packages/sdk-python`,
`packages/shared-types`, worker processes, Playwright tests.

## Security notes

- API keys are random, shown once, and stored only as SHA-256 hashes.
- Every query is scoped by `organization_id`; agents are looked up with the org filter, so
  another tenant's agent ID returns 404.
- Memory deletion archives the memory. Source events and version snapshots are retained.
- No data-retention guarantee is made for third-party model providers; check SubQ's terms
  and your configuration before sending sensitive data.
