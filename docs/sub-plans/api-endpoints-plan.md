# API Endpoints — HTTP Surface for Ingest + Retrieval

> **⚠ Phase gate.** This plan ships a **Phase 1 prototype** intended for
> single-host, internal-only use (developer laptops, internal demos
> behind the VPN). It is **not** safe to deploy to anywhere reachable
> by external traffic until the [Production hardening](#production-hardening-phase-2)
> blockers (P2-1 through P2-6) have landed. Rationale and the full
> per-item backlog are at the bottom of this doc.

## Summary

Today the codebase exposes ingestion and retrieval as **library functions**:
`run_ingest_pipeline` (`xrag/pipelines/ingest.py`) and `run_rag` /
`run_retrieval` (`xrag/pipelines/rag.py`, `xrag/pipelines/helpers.py`).
There is no HTTP layer — a backend service has to import the package
directly.

This plan adds a thin **FastAPI service** under `xrag/api/` that wraps those
library calls in four HTTP endpoints, modeled after the
[Ragie API](https://docs.ragie.ai/reference/createdocument):

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/documents` | Upload PDF/DOCX, kick off async ingest, return `pending` doc record |
| `GET`  | `/documents/{document_id}` | Read current ingest status + metadata |
| `GET`  | `/documents/{document_id}/chunks` | Paginate the chunks indexed for that doc |
| `POST` | `/retrievals` | Pure retrieval (no generation) — embed query, return scored chunks |

### Decisions locked from kickoff

- **Async ingest only.** `POST /documents` returns `202` with
  `status: "pending"` immediately. Clients poll
  `GET /documents/{id}`. No `?wait=true` shortcut in v1.
- **SQLite document registry.** New table `documents` lives in
  `data/api/registry.db`. Single-file, no migrations framework — raw
  SQL DDL, version-bump-by-rebuild during dev.
- **Retrieval only on `/retrievals`.** No generation. A future
  `/generations` endpoint is listed under [Future work](#future-work).
- **No auth in v1.** `X-Tenant-ID` header (defaults to `"default"`)
  is the only tenant signal.
- **Lives in `xrag/api/`** inside this repo. Imports `xrag.pipelines.*`
  and `xrag.config.*` directly; ships as part of the same package.

### Phase split

Two phases, two scopes — keep them mentally separate.

| Phase | Scope | Where you can deploy it |
|---|---|---|
| **Phase 1 — Prototype** (this plan) | FastAPI + `BackgroundTasks` + SQLite + local-disk uploads + `X-Tenant-ID` header trust. End-to-end happy path, internal-only. | Developer laptop, single-host staging behind VPN. |
| **Phase 2 — Production cutover** ([§ Production hardening](#production-hardening-phase-2)) | Real job queue, Postgres, object storage, auth, idempotency, rate limiting, observability, health probes. | Anywhere reachable from outside the VPN. |

Implementation steps 1–12 deliver Phase 1. The production-hardening
backlog is broken into **P2-blockers** (must close before external
deploy) and **P2-30-day** (close in the first sprint after cutover),
each with concrete file targets and effort estimates.

### Non-goals (v1)

- Auth, API keys, rate limiting.
- Multi-worker uvicorn (single process; SQLite + in-process background
  task runner). Scaling notes are in [Future work](#future-work).
- Re-ingest semantics. Each `POST /documents` creates a new document
  row; replacing an existing doc is the caller's responsibility (delete
  then re-upload) — same constraint as `run_ingest_pipeline` itself.
- Generation endpoint. Out of scope on purpose.
- Webhooks / SSE / WebSocket progress streams. Polling only.
- Bulk upload. One file per request.
- Cancel an in-flight ingest.
- Document-level updates (PATCH). Only POST + GET.

## Architecture

### Component diagram

```
HTTP client
    │
    ▼
┌──────────────────────────── FastAPI app ───────────────────────────┐
│ xrag/api/main.py                                                    │
│   ├─ routes/documents.py      POST /documents, GET ...             │
│   └─ routes/retrievals.py     POST /retrievals                     │
│                                                                    │
│ xrag/api/services/                                                  │
│   ├─ ingest.py        ── BackgroundTask wrapper around              │
│   │                       run_ingest_pipeline + on_event status   │
│   │                       update on documents row                  │
│   └─ retrieval.py     ── builds embedding+vector_store+retriever  │
│                          once at startup, reuses per request       │
│                                                                    │
│ xrag/api/                                                           │
│   ├─ registry.py      ── SQLite docs table CRUD                    │
│   ├─ storage.py       ── staged-upload writer                      │
│   ├─ config.py        ── base AppConfig loader (env var)           │
│   └─ models.py        ── API request / response Pydantic schemas   │
└────────────────────────────────────────────────────────────────────┘
    │                       │
    ▼                       ▼
┌─────────────┐     ┌─────────────────────────────────────────────┐
│ SQLite      │     │ run_ingest_pipeline / run_retrieval         │
│ registry.db │     │  → unstructured / openai / qdrant           │
└─────────────┘     └─────────────────────────────────────────────┘
```

### Why FastAPI

- Pydantic is already pervasive in this repo (`AppConfig`,
  `IngestRequest`, `RetrievalConfig`). FastAPI's auto-derived OpenAPI
  schema falls out for free.
- `BackgroundTasks` covers v1's "kick off async work" needs without
  a queue broker. The ingest function is sync; FastAPI runs sync
  background tasks in its threadpool — no event-loop blocking.
- `UploadFile` handles streaming multipart uploads; we write straight
  to disk and never load full PDFs into memory.

### Module layout

```
xrag/api/
    __init__.py
    main.py                      # FastAPI app factory + lifespan
    config.py                    # ApiSettings + base AppConfig loader
    models.py                    # request/response Pydantic schemas
    registry.py                  # SQLite document registry
    storage.py                   # upload file staging (temp + permanent)
    routes/
        __init__.py
        documents.py
        retrievals.py
    services/
        __init__.py
        ingest.py                # BackgroundTask runner
        retrieval.py             # cached retriever singleton
    schema.sql                   # registry DDL — one source of truth

tests/unit/api/
    test_documents.py
    test_retrievals.py
    test_registry.py

data/api/                        # gitignored
    registry.db
    uploads/{tenant_id}/{document_id}/<original_filename>
```

`data/api/` is added to `.gitignore` (alongside `data/artifacts/`).

### How the API gets its AppConfig

The HTTP layer does not own a YAML schema — it leans on the existing
`AppConfig` model. At startup:

1. Read env var `RAG_API_BASE_CONFIG` (default
   `configs/rag-ir-mvp3.yml`) → load to `AppConfig` once via
   `xrag.config.loader.load_rag_config`.
2. Cache the parsed config on `app.state.base_config` for the
   lifetime of the process.
3. Per-request, **clone** the base config and override only the
   fields the request controls:
   - `sources`: replaced with the staged upload path.
   - `pipeline.tenant_id`: from `X-Tenant-ID` header.
   - `pipeline.doc_ids`: replaced with `[document_id]` for ingest;
     populated from `filter.document_id` for retrieval.

**Why this matters:** every other config knob (parser provider, chunker
strategy, embedding model, Qdrant URL, enrichment pipeline) is fixed
by the operator's choice of base YAML. The API's job is not to
re-expose those — it is to run a known-good pipeline against
caller-provided files. Operators who need different parser/chunker
configs run a second instance with a different `RAG_API_BASE_CONFIG`.

## API Design

All responses are JSON. Errors follow:

```json
{ "error": { "code": "document_not_found", "message": "..." } }
```

with the obvious HTTP status. Field naming uses **snake_case**.

### `POST /documents`

Upload a single file and start async ingestion.

**Request** — `multipart/form-data`:

| Field | Type | Required | Notes |
|---|---|---|---|
| `file` | binary | yes | PDF or DOCX. Max 100MB (configurable via `ApiSettings.max_upload_mb`). |
| `name` | string | no | Display name; defaults to the original filename. |
| `external_id` | string | no | Caller's stable ID. Stored on the row; not used for routing. |
| `metadata` | string (JSON) | no | Arbitrary `dict[str, str\|int\|float\|bool]`, ≤ 16 keys. Stored as JSON in registry, **not** propagated into chunk payloads in v1. |

Headers: `X-Tenant-ID` (optional, defaults to `"default"`).

**Validation:**
- `file.content_type` must be `application/pdf` or
  `application/vnd.openxmlformats-officedocument.wordprocessingml.document`.
  (Also accept `.pdf` / `.docx` extension as fallback.)
- File size ≤ `max_upload_mb`.
- `metadata` must parse as a flat dict of scalars.

**Response** — `202 Accepted`:

```json
{
  "id": "doc_01HXY...",
  "external_id": null,
  "tenant_id": "default",
  "name": "10-K-2024.pdf",
  "status": "pending",
  "chunk_count": 0,
  "metadata": {},
  "created_at": "2026-04-25T10:14:32Z",
  "updated_at": "2026-04-25T10:14:32Z"
}
```

`id` is server-generated: `doc_` + 26-char ULID (sortable, URL-safe).

**Side effects:**
1. File written to `data/api/uploads/{tenant_id}/{document_id}/<orig>`.
2. Row inserted into `documents` with `status="pending"`.
3. `BackgroundTask` enqueued: `run_ingest_for_document(document_id)`.

### `GET /documents/{document_id}`

Read current state of one document.

**Response** — `200 OK`:

```json
{
  "id": "doc_01HXY...",
  "external_id": null,
  "tenant_id": "default",
  "name": "10-K-2024.pdf",
  "status": "ready",
  "chunk_count": 142,
  "metadata": {},
  "error": null,
  "run_id": "20260425-101432-abcd",
  "collection": "rag_default",
  "created_at": "2026-04-25T10:14:32Z",
  "updated_at": "2026-04-25T10:17:08Z"
}
```

**`status` values:**

| Status | Meaning |
|---|---|
| `pending` | Row created, background task queued, not yet running. |
| `parsing` | Parser stage in progress. |
| `chunking` | Chunk stage in progress. |
| `indexing` | Embedding + vector-store stage in progress. |
| `ready` | All stages complete; chunks queryable. |
| `failed` | A stage raised; `error` field populated. |

The `pending → parsing → chunking → indexing → ready` transitions are
driven by `IngestEvent` `stage_started` callbacks (see
[Status update path](#status-update-path)).

**Errors:**
- `404 document_not_found` if no row matches `(tenant_id, document_id)`.

### `GET /documents/{document_id}/chunks`

Paginate the chunks indexed for one document.

**Query params:**

| Param | Type | Default | Notes |
|---|---|---|---|
| `limit` | int | 50 | 1 ≤ limit ≤ 200. |
| `cursor` | string | — | Opaque pagination token (Qdrant scroll offset, base64-encoded). |

**Response** — `200 OK`:

```json
{
  "document_id": "doc_01HXY...",
  "chunks": [
    {
      "chunk_id": "doc_01HXY:chunk:0",
      "content": "Item 1A. Risk Factors ...",
      "metadata": {
        "doc_id": "doc_01HXY...",
        "tenant_id": "default",
        "chunk_index": 0,
        "page_number": 12,
        "section_title": "Risk Factors",
        "chunk_strategy": "section_table"
      }
    }
  ],
  "next_cursor": "eyJvZmZzZXQiOiAiYWJjMTIzIn0="
}
```

`next_cursor` is `null` when there are no more pages.

**Behavior:**
- Returns `404` if the document row is missing.
- Returns `409 document_not_ready` if `status != "ready"`.
- Implementation uses Qdrant's `scroll()` with a `must` filter on
  `doc_id == document_id AND tenant_id == X`. The opaque cursor
  carries Qdrant's offset token (base64-encoded JSON).

### `POST /retrievals`

Run pure retrieval against the indexed corpus.

**Request body:**

```json
{
  "query": "what was free cash flow in 2023?",
  "top_k": 8,
  "filter": {
    "document_ids": ["doc_01HXY...", "doc_01HXZ..."]
  },
  "rerank": true
}
```

| Field | Type | Default | Notes |
|---|---|---|---|
| `query` | string | required | 1 ≤ len ≤ 4000 chars. |
| `top_k` | int | from base config (`retrieval.options.top_k` or 5) | 1 ≤ top_k ≤ 50. |
| `filter.document_ids` | string[] | — | Restrict retrieval to these documents. Optional. |
| `rerank` | bool | from base config (true if reranker block present and enabled) | Override the per-request reranker toggle. |

Headers: `X-Tenant-ID` (optional, defaults to `"default"`).

**Response** — `200 OK`:

```json
{
  "scored_chunks": [
    {
      "chunk_id": "doc_01HXY:chunk:42",
      "document_id": "doc_01HXY...",
      "content": "Free cash flow for 2023 was $4.2 billion ...",
      "score": 0.873,
      "metadata": {
        "page_number": 87,
        "section_title": "Liquidity and Capital Resources",
        "chunk_index": 42
      }
    }
  ]
}
```

**Behavior:**
- Tenant filter is **always** added (`tenant_id == X-Tenant-ID`),
  identical to `_apply_pipeline_filter` in `rag.py:21-35`.
- `filter.document_ids` becomes a Qdrant `MatchAny` on the `doc_id`
  payload key.
- Reranker built once at app startup (lazy on first call) and cached;
  `rerank=false` skips it for this request.
- No generation. We do not expose context concatenation or LLM calls
  on this endpoint.

**Errors:**
- `400 invalid_request` for malformed body / out-of-range params.
- `503 retrieval_not_configured` if `base_config.embedding`,
  `vector_store`, or `retrieval` is `None` (bad operator config).

## Status update path

The ingest service uses `IngestRequest.on_event` to keep
`documents.status` in sync. Mapping:

| `IngestEvent` | DB action |
|---|---|
| `stage_started(parser)` | `UPDATE documents SET status='parsing'` |
| `stage_started(preprocess)` | (no row change — implicit in `parsing`) |
| `stage_started(chunk)` | `UPDATE documents SET status='chunking'` |
| `stage_started(index)` | `UPDATE documents SET status='indexing'` |
| `stage_completed(index)` | `UPDATE documents SET status='ready', chunk_count=?, run_id=?, collection=?` (set after the function returns, not from the event itself) |
| `source_failed(...)` | Captured in `errors` collection; if any errors, end state is `failed`. |
| Exception escapes | `UPDATE documents SET status='failed', error=?` |

`updated_at` is bumped on every transition.

### Why not just one terminal "ready" / "failed"?

The intermediate states cost almost nothing (one extra row update per
stage) and make the polling UX much better — the UI can display
"Indexing 142 chunks…" instead of a generic "pending". They map 1:1
to the events the ingest module already emits.

## Data model

### `documents` table (SQLite)

```sql
-- xrag/api/schema.sql

CREATE TABLE IF NOT EXISTS documents (
    id              TEXT PRIMARY KEY,            -- "doc_" + ULID
    tenant_id       TEXT NOT NULL,
    external_id     TEXT,                        -- caller-supplied; unique per (tenant_id, external_id) when not NULL
    name            TEXT NOT NULL,
    mime            TEXT NOT NULL,
    size_bytes      INTEGER NOT NULL,
    file_path       TEXT NOT NULL,               -- where the staged upload lives

    status          TEXT NOT NULL CHECK (status IN
                      ('pending','parsing','chunking','indexing','ready','failed')),
    error           TEXT,                        -- failure message, NULL when status != 'failed'
    chunk_count     INTEGER NOT NULL DEFAULT 0,

    run_id          TEXT,                        -- ingest pipeline run_id once known
    collection      TEXT,                        -- Qdrant collection_name once indexed

    metadata_json   TEXT NOT NULL DEFAULT '{}',  -- caller-supplied metadata

    created_at      TEXT NOT NULL,               -- ISO8601 UTC
    updated_at      TEXT NOT NULL                -- ISO8601 UTC
);

CREATE INDEX IF NOT EXISTS idx_documents_tenant ON documents(tenant_id);
CREATE INDEX IF NOT EXISTS idx_documents_external_id
    ON documents(tenant_id, external_id) WHERE external_id IS NOT NULL;
```

**SQLite mode:** WAL (`PRAGMA journal_mode=WAL`) so background-task
writers don't block reads from request handlers.

**Connection handling:** one `sqlite3.Connection` per request via a
FastAPI dependency. The background task opens its own connection
(SQLite `Connection` is not thread-safe across threads). All DDL +
queries live in `xrag/api/registry.py`.

**Why no migrations framework?** v1 has one table. If the schema
changes during development, dropping `data/api/registry.db` and
re-uploading is acceptable; we are not promising data durability
across schema versions yet. Once that promise lands, switch to
`alembic` or a homegrown `schema_version` row.

## Module API sketches

```python
# xrag/api/models.py

class DocumentResponse(BaseModel):
    id: str
    external_id: str | None
    tenant_id: str
    name: str
    status: Literal["pending","parsing","chunking","indexing","ready","failed"]
    chunk_count: int
    metadata: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    run_id: str | None = None
    collection: str | None = None
    created_at: datetime
    updated_at: datetime


class ChunksPage(BaseModel):
    document_id: str
    chunks: list[ChunkRecord]
    next_cursor: str | None


class ChunkRecord(BaseModel):
    chunk_id: str
    content: str
    metadata: dict[str, Any]


class RetrievalRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    filter: RetrievalFilter | None = None
    rerank: bool | None = None


class RetrievalFilter(BaseModel):
    document_ids: list[str] | None = None


class ScoredChunk(BaseModel):
    chunk_id: str
    document_id: str | None
    content: str
    score: float
    metadata: dict[str, Any]


class RetrievalResponse(BaseModel):
    scored_chunks: list[ScoredChunk]
```

```python
# xrag/api/registry.py — key signatures only

def init_db(db_path: Path) -> None: ...

def insert_document(conn, *, tenant_id, name, mime, size, file_path,
                    external_id, metadata) -> DocumentRow: ...

def get_document(conn, *, tenant_id, document_id) -> DocumentRow | None: ...

def update_status(conn, *, document_id, status,
                  error=None, chunk_count=None,
                  run_id=None, collection=None) -> None: ...
```

```python
# xrag/api/services/ingest.py

def run_ingest_for_document(
    document_id: str,
    base_config: AppConfig,
    settings: Settings,
    db_path: Path,
) -> None:
    """Background task: load row, build per-request AppConfig, run pipeline,
    update status as IngestEvents arrive, finalize chunk_count + collection."""
```

```python
# xrag/api/services/retrieval.py

class RetrievalService:
    """Lazy singleton: builds embedding + vector_store + retriever +
    optional reranker once, reuses per request."""

    def __init__(self, base_config: AppConfig, settings: Settings) -> None: ...

    def retrieve(self, *, query: str, tenant_id: str,
                 top_k: int | None, document_ids: list[str] | None,
                 rerank: bool | None) -> list[dict[str, Any]]: ...
```

## Configuration surface

New `xrag/api/config.py`:

```python
class ApiSettings(BaseSettings):
    """API-process settings, separate from the ingestion AppConfig."""

    base_config_path: Path = Path("configs/rag-ir-mvp3.yml")
    db_path: Path = Path("data/api/registry.db")
    upload_dir: Path = Path("data/api/uploads")
    max_upload_mb: int = 100

    model_config = SettingsConfigDict(env_prefix="RAG_API_", env_file=".env")
```

Run with:

```bash
uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

## Implementation steps (in order)

Each step lands as its own commit; tests where noted.

1. **Add deps + project script** — `fastapi`, `uvicorn`,
   `python-multipart`, `python-ulid`. Add `[project.scripts]
   rag-api = "src.api.main:run"` invoking uvicorn programmatically so
   `uv run rag-api` works without remembering the module path.

2. **`xrag/api/config.py` + `ApiSettings`** — env-driven settings.
   Unit test: defaults + env override.

3. **`xrag/api/schema.sql` + `xrag/api/registry.py`** — DDL, CRUD
   helpers. Unit tests for `insert_document`, `update_status`,
   `get_document`, including the status state transitions.

4. **`xrag/api/storage.py`** — `stage_upload(file, tenant_id,
   document_id) -> Path`. Unit test: writes file, returns expected
   path, refuses bad mime types.

5. **`xrag/api/main.py` skeleton** — FastAPI app factory, `lifespan`
   that loads `base_config`, opens DB, runs `init_db`, builds
   `RetrievalService` lazily on first hit. Wire `routes/documents.py`
   and `routes/retrievals.py`.

6. **`POST /documents` route + `services/ingest.py`** — happy path.
   Background task updates status. Unit test: in-memory Qdrant,
   tiny PDF fixture (reuse the smallest one in
   `tests/unit/pipelines/`), assert row goes
   `pending → ... → ready` and chunks are queryable in Qdrant.

7. **`GET /documents/{id}` route** — straight registry lookup.
   Unit test: 404 for unknown id, 200 with full payload for
   existing row.

8. **`GET /documents/{id}/chunks` route** — Qdrant scroll +
   cursor encoding. Unit test: paginates with `limit=2` across a
   3-chunk doc and stops at `next_cursor=null`.

9. **`POST /retrievals` route + `services/retrieval.py`** — reuses
   `_apply_pipeline_filter` shape from `rag.py:21-35` (lift
   into a shared helper rather than duplicating). Unit test: tenant
   filter present, document_ids filter applied, reranker toggle
   works.

10. **Failure-path test** — break the ingest by passing a corrupt
    PDF; assert `status='failed'` and `error` populated; assert
    no Qdrant chunks were written for that doc.

11. **Docs** — update `CLAUDE.md` "CLI Entry Point" section with a
    new "HTTP API" section pointing to this plan; add
    `docs/api.md` with request/response examples (curl) and the
    polling pattern.

12. **`make api`** target — convenience wrapper that runs uvicorn
    with `--reload` against `configs/rag-ir-mvp3.yml`.

> **— END OF PHASE 1 —**
> At this point the API runs end-to-end on a single host. Internal
> demos and the dev loop are unblocked. **Do not deploy this build
> to anywhere external traffic can reach it.** The
> [Production hardening](#production-hardening-phase-2) backlog must
> close first — items P2-1 through P2-6 are blocking, P2-7 through
> P2-15 are first-30-days work.

## Refactor checklist

Small, locally scoped — each lands before / alongside the matching
implementation step.

| # | Change | File(s) | Why |
|---|---|---|---|
| 1 | Lift `_apply_pipeline_filter` from `rag.py:21-35` into `xrag/pipelines/helpers.py` so retrieval routes can reuse it. | `xrag/pipelines/rag.py`, `xrag/pipelines/helpers.py` | Avoid copy-pasting tenant + doc_id filter logic. |
| 2 | Add `Settings` injection to `run_rag` / `run_retrieval` (mirrors what `run_ingest_pipeline` already accepts). | `xrag/pipelines/rag.py`, `xrag/pipelines/helpers.py` | API holds one `Settings` per process; pipeline call sites should not re-call `get_settings()` mid-request. |
| 3 | Expose Qdrant `scroll(filter=...)` via the `BaseVectorStore` interface. Today `get_all` walks every chunk; we need a filtered + paginated variant. | `xrag/core/vector_store/base.py`, `xrag/core/vector_store/qdrant.py`, `xrag/core/vector_store/chroma.py` | `GET /documents/{id}/chunks` cannot use `get_all`. |

Item 3 is the biggest — it adds a new abstract method (`scroll(filter,
limit, cursor)`) that all vector stores must implement. Chroma's
implementation is straightforward (its API has equivalent filtering);
both implementations get a unit test.

## Production hardening (Phase 2)

The Phase 1 plan deliberately trades production-fitness for speed.
This section catalogues every gap, in priority order, with the
concrete change and an effort estimate. Each item is its own commit /
PR; the **P2-blockers** must all merge before any external deploy.

### Why call this out separately

The temptation, once Phase 1 runs end-to-end, is to ship it. Three
properties of the Phase 1 design make that unsafe:

1. **`X-Tenant-ID` is unauthenticated** — anyone who finds the URL
   can read any tenant's chunks by setting the header.
2. **`BackgroundTasks` runs in-process** — a uvicorn restart mid-ingest
   leaves rows stuck in `parsing` / `indexing` forever, with no
   retry path.
3. **SQLite + local disk uploads** are single-host. The system breaks
   the moment it runs on more than one pod / VM.

Items 1, 2, 3 alone are enough to keep this off the public internet.
The full list below also covers observability, idempotency, rate
limiting — the "how do we operate this" set.

### P2-blockers — must close before external deploy

| # | Change | Why | Files | Est. |
|---|---|---|---|---|
| **P2-1** | Replace `BackgroundTasks` with a real job queue. **Recommended:** Arq + Redis (async-native, ~150 LOC of integration). **Alt:** DB-backed work queue (no Redis dep, but write the worker loop yourself). The `documents` row plus a `worker_lease(document_id, leased_until)` row is enough; a separate `rag-api-worker` process polls. | A process crash mid-ingest must not strand a document in `parsing` forever. Need retry-on-crash + visibility + horizontal scale. | `xrag/api/services/ingest.py`, new `xrag/api/worker.py`, `pyproject.toml` (`arq` or `redis`) | 1–2 days |
| **P2-2** | Swap SQLite → Postgres. Same schema, same SQL. Use `asyncpg` directly (matches FastAPI's async story) or `psycopg` if sync is fine. Connection pool sized to `(workers × concurrency)`. | Multi-host workers cannot share SQLite. WAL mode helps single-host concurrency but breaks the moment two pods exist. | `xrag/api/registry.py`, `xrag/api/schema.sql` (TEXT timestamps → `TIMESTAMPTZ`), `xrag/api/config.py`, `pyproject.toml` | 0.5–1 day |
| **P2-3** | Move staged uploads from local disk to **object storage** (S3 / GCS) via the existing `artifact_store` abstraction. The ingest worker downloads to a temp dir before parsing. Add `s3` provider to `xrag/core/artifact_store/`. | Local disk doesn't survive multi-host deploys. Already on the ingest plan's future-work list — pull it forward. | `xrag/core/artifact_store/s3.py` (new), `xrag/api/storage.py`, `xrag/api/config.py` | 0.5 day |
| **P2-4** | **Auth.** API key per tenant, hashed (`argon2` or `bcrypt`) at rest. New table `tenants(id, key_hash, created_at, disabled_at)`. Middleware reads `Authorization: Bearer <key>` → resolves to tenant_id. Reject `X-Tenant-ID` entirely. CLI command `rag-api create-tenant <id>` returns one-time-display key. | Without this, anyone with the URL reads any tenant's data. **This is the #1 deploy blocker.** | `xrag/api/auth.py` (new), `xrag/api/registry.py` (tenants table), `xrag/cli.py` (admin command), `xrag/api/main.py` (middleware) | 1 day |
| **P2-5** | Idempotency. (a) **`Idempotency-Key` header**: cache `(tenant_id, key) → response` for 24h in `idempotency_keys` table. (b) **Content-hash dedup**: SHA-256 the upload, store on the row, refuse second upload with same hash + tenant unless `?force=true`. Both layers — they protect against different failure modes. | Network retries duplicate documents → duplicate chunks → duplicate OpenAI spend. Stripe-style idempotency is the standard. | `xrag/api/registry.py`, `xrag/api/routes/documents.py` | 0.5 day |
| **P2-6** | Rate limiting. Per-tenant token bucket: 10 uploads/min, 100 retrievals/min (configurable in `ApiSettings`). Use `slowapi` — drops in as a FastAPI middleware, backed by Redis (already there from P2-1). | One client uploading 1000 PDFs DoS's the queue and burns spend. Tenant-scoped buckets contain blast radius. | `pyproject.toml` (`slowapi`), `xrag/api/main.py`, `xrag/api/config.py` | 0.25 day |

**Estimated total for P2-blockers: 4–6 days.**

### P2-30-day backlog — close in the first sprint after cutover

These are not deploy gates, but the system is hard to operate without
them. Each is one commit.

| # | Change | Files | Est. |
|---|---|---|---|
| **P2-7** | **Observability.** Structured JSON logs with `request_id` (generated middleware) threaded through ingest task + every pipeline call. Prometheus metrics on `/metrics` (request count, latency p50/p95/p99 per route, ingest duration per stage, queue depth). OTEL traces on each route — the pipeline already has `xrag/core/tracing/`; extend over HTTP. | `xrag/api/middleware/logging.py`, `xrag/api/middleware/metrics.py`, `xrag/api/main.py`, `pyproject.toml` (`structlog`, `prometheus-client`, `opentelemetry-instrumentation-fastapi`) | 1 day |
| **P2-8** | **Health + readiness probes.** `/healthz` (process up — always 200). `/readyz` (DB ping + Qdrant ping + embedding service reachable — 503 if any fail). K8s won't deploy without these. | `xrag/api/routes/health.py` | 0.25 day |
| **P2-9** | **Real MIME sniffing.** `python-magic` (libmagic) reads the actual file bytes; reject if it doesn't match `application/pdf` / DOCX. Client-supplied `content_type` is advisory only. | `xrag/api/storage.py`, `pyproject.toml` (`python-magic`) | 0.25 day |
| **P2-10** | **Per-stage timeouts.** Wrap parser / embed / index in `asyncio.wait_for` (or thread-based equivalent for sync stages). Defaults: parser 5min, chunk 1min, embed 10min, index 5min — all in `ApiSettings`. Cancellation propagates as a `failed` status with a clear `error`. | `xrag/api/services/ingest.py`, possibly `xrag/pipelines/ingest.py` (cancellation hook) | 0.5 day |
| **P2-11** | **Retry endpoint.** `POST /documents/{id}:retry` re-queues a `failed` document. Cheap once the queue from P2-1 exists. Increment a `retry_count` column; reject after 3 attempts. | `xrag/api/routes/documents.py`, `xrag/api/registry.py` | 0.25 day |
| **P2-12** | **API versioning.** Mount routes under `/v1/`. Costs nothing now, locks you out of breaking changes if you skip it. | `xrag/api/main.py` | 5 min |
| **P2-13** | **Progress percentage.** Persist `progress_pct` on `documents`. The pipeline already emits `ProgressTick(completed, total)` — wire it into the on_event callback. Surface in `GET /documents/{id}`. Big UX win for free. | `xrag/api/services/ingest.py`, `xrag/api/registry.py`, `xrag/api/models.py` | 0.25 day |
| **P2-14** | **Reconciliation job.** Cron / scheduled task: find rows in `parsing` / `chunking` / `indexing` older than `2 × max_stage_timeout` and mark them `failed` with reason `"stranded"`. Belt-and-braces against the queue dropping a job. | New `xrag/api/jobs/reconcile.py`, runs via `arq.cron_jobs` (P2-1) | 0.5 day |
| **P2-15** | **Strict tenant_id validation.** Regex `^[a-z0-9_-]{1,64}$` enforced in middleware. Hash tenant_id (SHA-256, first 16 hex) for the upload directory name so user-supplied input never lands on disk verbatim. Defends against path traversal even if validation slips. | `xrag/api/auth.py`, `xrag/api/storage.py` | 0.25 day |

**Estimated total for P2-30-day: 4 days.**

### Polish (P3 — nice to have, not tied to a deploy gate)

- **CORS middleware** (only matters for browser clients).
- **Strict `metadata` schema validation** in Pydantic (key length, value
  type/length, max keys).
- **Gate `/docs` and `/redoc`** behind auth in production deploys.
- **Integration tests** against a real Qdrant + real PDF corpus (not
  just in-memory).
- **Load tests** — `locust` or `k6` profile against a representative
  doc set.
- **Dockerfile + Helm chart / `compose.yml`** — Phase 1 has zero
  deployment manifest.
- **Webhooks instead of polling** — `POST` configurable URL when a
  doc flips to `ready` / `failed`. Already in [Future work](#future-work).

### Suggested order if you do all of Phase 2

1. P2-2 (Postgres) — touches schema, do early
2. P2-1 (queue) — second-order: queue table can live in Postgres if you go DB-backed
3. P2-4 (auth) — required before any external eyes
4. P2-3 (object storage)
5. P2-5 (idempotency) + P2-6 (rate limit) — small, ship together
6. P2-12 (versioning) — trivial, do anytime, but earlier is better (URL change)
7. **Cutover gate.** Everything above must be merged + deployed.
8. P2-7 → P2-15 in any order over the first sprint.

### What to remove from `Future work` after Phase 2 lands

The original `Future work` list pre-dates this hardening section.
Once Phase 2 ships, the following move from "future" to "done":

- ~~Auth~~ (P2-4)
- ~~External queue~~ (P2-1)
- ~~Postgres registry~~ (P2-2)

The remaining `Future work` items (`/generations`, SSE streaming,
DELETE / PATCH endpoints, bulk upload, metadata propagation,
re-ingest semantics) stay valid post-cutover.

## Open questions

- **Document ID format.** `doc_` + ULID is my pick (sortable, URL-safe,
  collision-resistant). Alternatives: bare UUID4 (matches
  Ragie's response shape but loses time-ordering), or a `doc_id`
  derived from the file's content hash (would enable
  natural dedup but blocks the "uploaded twice on purpose"
  workflow). Defer the dedup case to future work.
- **Should `metadata` propagate into chunk payloads?** Ragie does this
  — a `filter` on `/retrievals` can match any metadata key. v1 leaves
  metadata at the document level only; if we propagate later, we
  need to thread it into `SourceConfig` so the chunker writes it onto
  every chunk payload. Worth doing once we hit the first real query
  case for it.
- **Where do staged uploads live after ingest succeeds?** v1 keeps
  them under `data/api/uploads/` indefinitely (cheap, enables
  re-ingest). A retention job is future work.
- **Multi-worker uvicorn.** SQLite + WAL handles a few concurrent
  workers fine for reads; concurrent ingest writers are bounded by
  one row per upload so contention is low. We do not target this
  in v1, but nothing in the design breaks it.

## Future work

Captured so we do not lose them. Each becomes its own sub-plan when
it lands.

- **`POST /generations`.** Wraps `run_rag` — same retrieval
  filter shape, returns `{answer, model, context_chunk_ids,
  scored_chunks}`. The retrieval service already does the heavy
  lifting; this is mostly plumbing the generator + tracer.
- **Auth.** Tenant API keys (header `Authorization: Bearer ...`),
  hashed in a `tenants` table.
- **Streaming progress.** SSE on `GET /documents/{id}/events` —
  same `IngestEvent` union the pipeline already emits, just over
  the wire. Replaces polling for hot UIs.
- **Webhook on completion.** `POST` configurable URL when a doc
  flips to `ready` / `failed`.
- **DELETE endpoints.** `DELETE /documents/{id}` — remove the row,
  delete file, scrub Qdrant chunks by `doc_id` filter. Needs the
  vector-store-level `delete_by_filter` already listed in the
  ingest plan's future work.
- **PATCH metadata.** Update `documents.metadata_json` without
  re-ingesting. Cheap once the table exists.
- **Bulk upload.** `POST /documents:batch` accepts a zip / multiple
  files, fans out N background tasks.
- **External queue.** Replace `BackgroundTasks` with Celery / RQ /
  Arq once we have multi-host workers.
- **Postgres registry.** Drop SQLite when concurrent multi-host
  workers + persistent durability matter. Same schema, switch
  driver via SQLAlchemy or asyncpg.
- **Metadata propagation into chunks.** Make `metadata` on
  `POST /documents` queryable via `filter` on `/retrievals`.
- **Re-ingest semantics.** `POST /documents/{id}:reindex` — purge
  prior chunks for that doc_id, re-run pipeline. Depends on the
  `delete_by_filter` capability above.
