# Architecture and status

## Implemented and tested (PostgreSQL + pgvector)

| Area | Where |
|---|---|
| Alembic migrations: `0001` initial schema, `0002` intelligence layer; upgrade/downgrade tested | `migrations/`, `tests/test_migrations.py` |
| Models match migrations (drift check) | `tests/test_migrations.py` |
| Workspaces, hashed API keys, org- and agent-scoped access | `routes.py`, `services/access.py` |
| Append-only source events, idempotent ingestion | `services/memory_store.py` |
| Derived memories with provenance; versions on every change; audit log | `services/memory_store.py` |
| Embedding layer: provider interface, OpenAI-compatible HTTP client (batching, retries, dimension validation), pgvector storage, versioned by model, re-embed | `embeddings/`, `services/embedding_service.py` |
| Hybrid retrieval: semantic + keyword + exact phrase, importance, confidence, recency, temporal filter, type filter, dedupe, per-signal breakdown, supersession and unverified penalties | `services/retrieval.py` |
| Extraction from raw events via Savant: chunking, strict validation, evidence-ID verification, confidence policy, inference handling, duplicate detection, partial-failure handling | `services/extraction.py` |
| Relationships (7 types), source evidence, timestamps, unique triples, developer resolution (confirm supersede / dismiss) | `services/relationships.py` |
| Contradiction detection: heuristic, creates `needs_review` links; never auto-supersedes | `services/contradictions.py` |
| Consolidation pass: duplicate grouping recorded as `related_to`; nothing deleted | `services/consolidation.py` |
| Jobs: idempotent enqueue, atomic claim, bounded retries, dead-letter, status API | `services/jobs.py`, `services/dispatch.py` |
| Redis transport and worker, verified end to end (API → Redis → worker → pgvector) | `queue.py`, `worker.py` |
| Savant client contract (URL, auth, body, error handling) | `providers/subq.py`, mock-tested |

## Not verified

- **Live SubQ Savant.** No API key was available. Extraction and reconstruction have been tested
  only against scripted providers. The endpoint, auth, body fields and response shape match
  SubQ's documentation, but a real call has not been made.
- **Semantic retrieval quality.** The only embedder with live testing is the lexical dev fallback,
  which cannot match "database platform" to "Supabase". Real semantic quality needs an embedding
  endpoint and a live test (`test_live_semantic_match_without_shared_keywords`, currently skipped).

## Known limitations

- Contradiction detection is lexical. It misses conflicts that share no subject terms, such as a
  preference for PostgreSQL followed by a Supabase decision. A test pins this gap. The planned fix is
  LLM-based classification of candidate pairs.
- Retrieval loads up to 5,000 candidate memories per agent and ranks them in Python. It needs an
  index-driven top-k path (pgvector ORDER BY + keyword index) before large agents.
- Retry backoff is not implemented in the worker. Failed jobs are re-queued immediately, bounded by
  `max_attempts`.
- Extraction retries re-run every chunk. Duplicates are skipped, but the model calls are repeated.
- The worker loop is covered by an end-to-end smoke run, not by an automated test.
- `usage` reports counts only. Token and latency metering are not implemented.
- Not built yet: web app, TypeScript and Python SDKs, webhooks, rate limiting, benchmark dataset,
  Playwright tests.

## Data model

`organizations` → `api_keys`, `agents` → `memory_events` (immutable originals) → `memories`
(derived, `source_event_id`, `content_hash`) → `memory_versions` (snapshot before each change) and
`memory_embeddings` (pgvector, one per memory per model). `memory_relationships` link memories.
`consolidation_jobs` track background work. `audit_logs` record writes.
