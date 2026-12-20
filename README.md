# RECALL

Memory infrastructure for intelligent agents. RECALL stores what an agent experiences as
immutable source events, derives structured memories from them, links related memories, flags
conflicts for review, and lets developers retrieve memories or reconstruct an agent's history
with evidence attached.

> **Status: backend core, not production-ready.** The API, Alembic migrations, embeddings,
> hybrid retrieval, extraction, relationships, contradiction review and Redis-backed jobs are
> implemented and tested against PostgreSQL + pgvector. The web app and SDKs are not built yet.
> **Live SubQ Savant and live embedding providers have not been verified** (no credentials were
> available). See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full status table.

## Requirements

- Python 3.13
- PostgreSQL 14+ with the `pgvector` extension installed on the server
- Redis (optional; only needed for background workers)

## Quick start (Docker)

```bash
cp .env.example .env            # add your keys; never commit .env
docker compose up -d postgres redis
docker compose run --rm api alembic upgrade head
docker compose up api
```

## Local development

```bash
cd apps/api
pip install -r requirements.txt
export RECALL_DATABASE_URL=postgresql+psycopg://recall:recall@localhost:5432/recall
alembic upgrade head
uvicorn recall_api.main:app --reload
```

## Database migrations

The schema is managed only by Alembic. `create_all` is not used.

| Command | Effect |
|---|---|
| `alembic upgrade head` | Bring any database to the latest schema. Safe to re-run. |
| `alembic downgrade 0001` | Remove the intelligence layer (embeddings, relationships, jobs, `content_hash`). Source events, memories and versions are kept. |
| `alembic current` | Show the revision the database is at. |
| `alembic stamp 0001` | Mark a database that was created by the earlier `create_all` build as already at the initial schema, without touching data. Then run `upgrade head`. |

Migrations need the `vector` extension. A superuser (or a role allowed to `CREATE EXTENSION`)
must run `0001` once on a new database.

Running `pytest` requires the same PostgreSQL. It creates and drops the schema of a database
whose name ends in `_test`. Set `RECALL_TEST_DATABASE_URL` to choose it.

## Configuration

All settings use the `RECALL_` prefix. See `.env.example`.

| Variable | Default | Purpose |
|---|---|---|
| `RECALL_DATABASE_URL` | local `recall` DB | PostgreSQL connection |
| `RECALL_AUTO_MIGRATE` | `false` | Run migrations at startup (prefer the explicit command) |
| `RECALL_SUBQ_API_KEY` | unset | SubQ Savant. Unset means reconstruction and extraction return 503 |
| `RECALL_SUBQ_MODEL` | `subq-savant-1.4` | Model id |
| `RECALL_EMBEDDING_PROVIDER` | `hashing` | `hashing` is **lexical only, not semantic**. Use `openai` for semantic search |
| `RECALL_EMBEDDING_API_KEY` | unset | Key for the OpenAI-compatible `/embeddings` endpoint |
| `RECALL_EMBEDDING_BASE_URL` | `https://api.openai.com/v1` | Any OpenAI-compatible base URL |
| `RECALL_EMBEDDING_MODEL` | `text-embedding-3-small` | Requested with `dimensions=384` |
| `RECALL_REDIS_URL` | unset | When set, jobs go to Redis and run in the worker. When unset, jobs run inline |
| `RECALL_JOB_MAX_ATTEMPTS` | `3` | Attempts before a job is dead-lettered |

The embedding column width is fixed at 384 dimensions (`recall_api/config.py`, migration `0002`).
Changing it requires a new migration.

## Running the worker

```bash
RECALL_REDIS_URL=redis://localhost:6379/0 python -m recall_api.worker
```

Jobs: `extract`, `embed`, `contradictions`, `consolidate`. Each job is idempotent (keyed) and
recorded in `consolidation_jobs`. Failed jobs are retried up to `RECALL_JOB_MAX_ATTEMPTS` and then
moved to the dead-letter list in Redis. Check job state at `GET /v1/jobs/{id}`.

## Quick API example

```bash
# 1. Create a workspace. The API key is returned once; only its hash is stored.
curl -s -X POST localhost:8000/v1/workspaces -H 'content-type: application/json' -d '{"name":"Acme"}'

# 2. Create an agent
curl -s -X POST localhost:8000/v1/agents -H "authorization: Bearer $KEY" \
  -H 'content-type: application/json' -d '{"name":"Research Agent"}'

# 3. Store a memory (external_id makes the call idempotent)
curl -s -X POST localhost:8000/v1/memories -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"agent_id":"<agent id>","content":"The project selected Supabase.","type":"decision","external_id":"evt-1"}'

# 4. Hybrid search. Returns the score, a per-signal breakdown and source references.
curl -s -X POST localhost:8000/v1/recall -H "authorization: Bearer $KEY" -H 'content-type: application/json' \
  -d '{"agent_id":"<agent id>","query":"what did we select"}'
```

Other endpoints (see `/docs` when the API runs): memory versions, batch ingestion, extraction from
raw events (`POST /v1/agents/{id}/extract`), embeddings and status, consolidation, job status,
relationship listing and review (`POST /v1/relationships/{id}/resolve`), timeline, and usage.

## How retrieval ranks memories

`recall_api/services/retrieval.py` documents the formula. Relevance combines semantic similarity
(only when vectors come from a real embedding model), keyword overlap and exact phrase matches.
Importance, confidence and recency then adjust it. Superseded memories, memories with a pending
conflict, and unverified inferences are penalized **after** relevance, so vector similarity alone
cannot lift an outdated memory above a current verified one. Duplicates collapse to one result.
Every response includes `breakdown` for each hit.

## How SubQ Savant powers extraction and reconstruction

SubQ Savant is called only through `recall_api/providers/subq.py`, behind the `LLMProvider`
interface. It is used for:

- **Extraction** (`extract` jobs): raw events are sent in chunks with a JSON schema. Each
  candidate is validated; its source event IDs must appear in the chunk sent. Inferences are
  stored as unverified. Source events are never modified.
- **Reconstruction** (`POST /v1/context/reconstruct`): one broad request over the agent's history
  within `RECALL_DEEP_RECALL_TOKEN_BUDGET`. The response reports `coverage: complete | partial` and
  lists any evidence IDs that were rejected.

Savant is **not** used for embeddings; SubQ exposes no embeddings endpoint.

## Security notes

- API keys are random, shown once, and stored only as SHA-256 hashes.
- Every query is scoped by `organization_id`. A foreign tenant's IDs return 404.
- Deletion archives memories; source events, versions and relationships are kept.
- Stored content is treated as untrusted in every prompt.
- No data-retention guarantee is made for third-party model providers. Check their terms before
  sending sensitive data.

## Tests

```bash
cd apps/api
export RECALL_TEST_DATABASE_URL=postgresql+psycopg://recall:recall@localhost:5432/recall_test
export RECALL_TEST_REDIS=redis://localhost:6379/0   # optional; enables the Redis queue test
python -m pytest -q
```

Test doubles (`EmbedDouble`, `SemanticDouble`, `ScriptedProvider`, `FakeProvider`) exercise the
pipeline and are never reported as live results. Live tests in `tests/test_live_providers.py` run
only when `RECALL_SUBQ_API_KEY` or `RECALL_EMBEDDING_API_KEY` is set. A skipped live test is not a
passing live test.
