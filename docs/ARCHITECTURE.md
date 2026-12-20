# Architecture

## Implemented

| Area | Status | Where |
|---|---|---|
| Workspaces + hashed API keys | Done, tested | `routes.py`, `security.py`, `services/access.py` |
| Agents (create, list, get, org-scoped) | Done, tested | `routes.py` |
| Source events (append-only, idempotent on `external_id`) | Done, tested | `services/memory_store.py` |
| Derived memories with source link + extraction metadata | Done, tested | `models.py` |
| Memory update/archive with version snapshots + audit log | Done, tested | `services/memory_store.py` |
| Batch ingestion | Done, tested | `routes.py` |
| Keyword retrieval with `as_of` temporal filter | Done, tested | `services/retrieval.py` |
| Savant provider abstraction + SubQ client | Done, client contract tested with mock transport | `providers/` |
| Deep reconstruction with evidence validation, budget, coverage | Done, tested with fake provider | `services/reconstruction.py` |
| Timeline (raw events) and usage counts | Done, basic | `routes.py` |

## Not implemented yet

- Embeddings and semantic search (retrieval is keyword overlap only).
- Relationship graph tables, contradiction detection, consolidation worker, Redis queues.
- Derived-memory extraction from raw conversation text (currently developer-supplied facts only).
- Memory versions endpoint, rate limiting, webhooks, Postgres migrations (tables are created via
  `create_all`; Alembic is needed before production).
- Web app, TypeScript and Python SDKs, OpenAPI polish, benchmark dataset.

## Data model

`organizations` → `api_keys`, `agents` → `memory_events` (immutable originals) → `memories`
(derived, `source_event_id`) → `memory_versions` (snapshots before each change). `audit_logs`
records every write.

## Design decisions

- SQLAlchemy keeps Postgres possible; tests use SQLite. Postgres-specific features are not used yet.
- Soft delete only. Source history is never removed by the API.
- Model output is never trusted: evidence IDs are checked and unknown ones reported.
