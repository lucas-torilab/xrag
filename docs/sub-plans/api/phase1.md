# Phase 1 — Implementation Plan

> **Scope.** Stand up the HTTP surface end-to-end on a single host
> with **four endpoints, no auth**. Companion docs:
> [`apis_design.md`](apis_design.md) (full contract, all phases),
> [`system.md`](system.md) (architecture), [`database.md`](database.md)
> (persistence). Phase 2 hardening is tracked in
> [`docs/sub-plans/api-endpoints-plan.md`](../../docs/sub-plans/api-endpoints-plan.md)
> — **do not** start it before Phase 1 ships.
>
> This file is the implementation brief. Each numbered step lands as
> its own commit; tests where called out.

---

## 1. Scope

### 1.1 In scope (the only four endpoints)

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/documents` | Upload PDF/DOCX, kick off async ingest, return `pending` row. |
| `GET`  | `/v1/documents/{document_id}` | Read current ingest status + metadata. |
| `GET`  | `/v1/documents/{document_id}/chunks` | Paginate chunks indexed for that doc. |
| `POST` | `/v1/retrievals` | Pure retrieval (no generation) — embed query, return scored chunks. |

Field shapes match the contracts in [`apis_design.md` § 3 and § 4](apis_design.md#3-documents).

### 1.2 Out of scope (defer to Phase 2 or later)

- Auth, API keys, bearer tokens, rate limiting.
- `GET /v1/documents` (list), `DELETE`, `PATCH /metadata`, `:retry`,
  `:reindex`.
- `POST /v1/generations`, partitions, instructions, connectors.
- Webhooks, SSE, WebSocket progress streams. Polling only.
- Bulk upload, cancel-in-flight.
- `Idempotency-Key` header (advisory: clients should still send it;
  Phase 1 simply ignores it).
- Multi-worker uvicorn, Postgres, object storage, real job queue.
- `recency_bias`, `max_chunks_per_document` (defer to Phase 2 — they
  are listed in `apis_design.md` § 4 but not implemented in v1).
- Metadata propagation into chunk payloads. `metadata` lives only on
  the `documents` row.

### 1.3 Trust model

`X-Tenant-ID` header (default `"default"`) is the **only** tenant
signal. Treat it as a tag, not a credential. Deploy Phase 1 only
behind a VPN or on developer laptops. Producing a build that ships
to the public internet without Phase 2 is a deploy gate violation.

---

## 2. Module layout

```
src/api/
  __init__.py
  main.py                # FastAPI app factory + lifespan + run() entrypoint
  config.py              # ApiSettings (env-driven)
  models.py              # API request/response Pydantic schemas
  registry.py            # SQLite documents-table CRUD
  storage.py             # multipart staging on local disk
  errors.py              # error envelope + HTTPException subclasses
  schema.sql             # DDL — single source of truth for the table
  routes/
    __init__.py
    documents.py
    retrievals.py
  services/
    __init__.py
    ingest.py            # BackgroundTask runner + IngestEvent → row mapper
    retrieval.py         # cached RetrievalService (lazy singleton)

tests/unit/api/
  conftest.py            # in-memory Qdrant, tmp SQLite, AsyncClient fixtures
  test_documents.py
  test_retrievals.py
  test_registry.py
  test_storage.py

data/api/                # gitignored
  registry.db
  uploads/{tenant_id}/{document_id}/<original_filename>
```

Add `data/api/` to `.gitignore` alongside `data/artifacts/`.

---

## 3. Configuration

### 3.1 `ApiSettings` (new — `src/api/config.py`)

```python
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class ApiSettings(BaseSettings):
    """Phase-1 API process settings, separate from AppConfig."""

    base_config_path: Path = Path("configs/rag-ir-mvp3.yml")
    db_path: Path = Path("data/api/registry.db")
    upload_dir: Path = Path("data/api/uploads")
    max_upload_mb: int = 100
    max_query_chars: int = 4000
    max_top_k: int = 50

    model_config = SettingsConfigDict(env_prefix="RAG_API_", env_file=".env")
```

All knobs override via env vars (`RAG_API_BASE_CONFIG`,
`RAG_API_DB_PATH`, ...). Required behaviour: defaults work zero-config
on a freshly cloned repo with `configs/rag-ir-mvp3.yml` present.

### 3.2 Base `AppConfig`

Loaded **once** at lifespan start. Pinned on `app.state.base_config`.
Cloned per request (deep copy) for the fields that change at request
scope — see `system.md` § 4.2.

---

## 4. Schema

### 4.1 `src/api/schema.sql`

```sql
CREATE TABLE IF NOT EXISTS documents (
    -- identity
    id              TEXT PRIMARY KEY,            -- "doc_" + 26-char ULID
    tenant_id       TEXT NOT NULL,
    external_id     TEXT,

    -- file metadata
    name            TEXT NOT NULL,
    mime            TEXT NOT NULL,
    size_bytes      INTEGER NOT NULL,
    file_path       TEXT NOT NULL,

    -- lifecycle
    status          TEXT NOT NULL CHECK (status IN
                      ('pending','parsing','chunking','indexing','ready','failed')),
    progress_pct    INTEGER NOT NULL DEFAULT 0
                      CHECK (progress_pct BETWEEN 0 AND 100),
    error           TEXT,
    chunk_count     INTEGER NOT NULL DEFAULT 0,

    -- pipeline cross-refs (set once status = 'ready')
    run_id          TEXT,
    collection      TEXT,

    -- caller payload
    metadata_json   TEXT NOT NULL DEFAULT '{}',

    -- timestamps (ISO 8601 UTC, ms precision)
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_tenant_created
    ON documents(tenant_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_documents_tenant_external
    ON documents(tenant_id, external_id) WHERE external_id IS NOT NULL;
```

`init_db(db_path)` runs the file at startup. WAL mode set per
connection: `PRAGMA journal_mode=WAL`. No migrations framework — drop
`data/api/registry.db` to reset during development.

Phase 1 does **not** carry these (deferred to Phase 2): `partition`,
`content_hash`, `retry_count`, foreign keys to `tenants`/`partitions`,
GIN indexes. Adding them is non-breaking; their absence is documented
in `database.md`.

---

## 5. Endpoint contracts (Phase 1)

The four endpoints. Field shapes are the Phase-1 subset of
`apis_design.md`.

### 5.1 `POST /v1/documents`

**Request — `multipart/form-data`:**

| Field | Type | Required | Notes |
|---|---|---|---|
| `file` | binary | yes | PDF or DOCX; size ≤ `ApiSettings.max_upload_mb`. |
| `name` | string | no | Defaults to original filename. |
| `external_id` | string | no | Caller's stable id. Stored verbatim. |
| `metadata` | string (JSON) | no | Flat dict, ≤ 16 keys, scalar values. |

**Header:** `X-Tenant-ID` (default `"default"`).

**Validation:**
- `Content-Type` must be `application/pdf` or
  `application/vnd.openxmlformats-officedocument.wordprocessingml.document`,
  with `.pdf` / `.docx` suffix accepted as fallback when the client
  sent a generic MIME.
- File size ≤ `max_upload_mb`.
- `metadata` parses as JSON dict; reject lists/scalars at the top
  level. No deep nesting.

**Response — `202 Accepted`:** `DocumentResponse` (see § 5.2).

**Side effects:**
1. Stage file → `data/api/uploads/{tenant_id}/{document_id}/{name}`.
2. `INSERT INTO documents (..., status='pending', progress_pct=0)`.
3. `BackgroundTasks.add_task(run_ingest_for_document, document_id, tenant_id)`.

**Errors:** `400 invalid_request`, `413 payload_too_large`,
`415 unsupported_media_type`, `422 validation_error`.

### 5.2 `GET /v1/documents/{document_id}`

Read one document. `404 document_not_found` when no row matches
`(tenant_id, document_id)`.

`DocumentResponse` shape (Phase 1 subset — full shape in
`apis_design.md` § 3.1):

```json
{
  "id": "doc_01HXY...",
  "external_id": null,
  "tenant_id": "default",
  "name": "10-K-2024.pdf",
  "mime": "application/pdf",
  "size_bytes": 4823914,
  "status": "pending",
  "progress_pct": 0,
  "chunk_count": 0,
  "metadata": {},
  "error": null,
  "run_id": null,
  "collection": null,
  "created_at": "2026-04-26T08:14:32.512Z",
  "updated_at": "2026-04-26T08:14:32.512Z"
}
```

The `partition` field shipped in the Phase-2 contract is **omitted**
in Phase 1 responses. Adding it later is additive.

### 5.3 `GET /v1/documents/{document_id}/chunks`

Paginate chunks. Sorted by `chunk_index ASC` (mirrors Ragie).

**Query params:**

| Name | Type | Default | Notes |
|---|---|---|---|
| `cursor` | string | — | Opaque continuation token, base64(`{"o":"<qdrant_offset>"}`). |
| `page_size` | int | 10 | 1–100. |

`start_index` / `end_index` are **deferred** to Phase 2 — they are
useful but not blocking, and the cursor already covers the basic
"page through everything" case.

**Response — `200 OK`:**

```json
{
  "document_id": "doc_01HXY...",
  "chunks": [
    {
      "id": "doc_01HXY:chunk:42",
      "document_id": "doc_01HXY...",
      "index": 42,
      "text": "Free cash flow for 2023 was ...",
      "metadata": {
        "chunk_strategy": "section_table",
        "chunk_type": "text",
        "page_number": 87,
        "heading_path": ["Liquidity and Capital Resources"],
        "parent_chunk_id": "doc_01HXY:chunk:39",
        "child_chunk_ids": []
      }
    }
  ],
  "pagination": { "next_cursor": null, "has_more": false }
}
```

**Errors:** `404 document_not_found`, `409 document_not_ready` while
`status != 'ready'`.

**Implementation:** `BaseVectorStore.scroll(filter=..., limit=...,
cursor=...)` — new method introduced in this work (refactor item 3
below). Filter is `tenant_id == X AND doc_id == document_id`. Field
projection (renames `chunk_id → id`, `doc_id → document_id`,
`chunk_index → index`, `content → text`) lives in
`src/api/routes/documents.py` — chunk records keep their internal
names everywhere else.

### 5.4 `POST /v1/retrievals`

Pure retrieval. No generation, no reranker rebuild per request.

**Request:**

```json
{
  "query": "what was free cash flow in 2023?",
  "top_k": 8,
  "rerank": true,
  "filter": {
    "document_id": { "$in": ["doc_01HXY...", "doc_01HXZ..."] }
  }
}
```

| Field | Type | Default | Notes |
|---|---|---|---|
| `query` | string | required | 1 ≤ len ≤ `ApiSettings.max_query_chars`. |
| `top_k` | int | base config (`retrieval.options.top_k`, fallback 8) | 1–`ApiSettings.max_top_k`. |
| `rerank` | bool | base config (`retrieval.reranker.enable`) | Per-request override. |
| `filter` | object | — | Mongo-style. **Phase-1 supported subset:** `document_id` with `$eq` (scalar) or `$in` (array). Anything else → `400 invalid_request`. |

`max_chunks_per_document` and `recency_bias` are **deferred**.

**Response — `200 OK`:**

```json
{
  "scored_chunks": [
    {
      "id": "doc_01HXY:chunk:42",
      "document_id": "doc_01HXY...",
      "index": 42,
      "text": "Free cash flow for 2023 was $4.2 billion ...",
      "score": 0.873,
      "metadata": {
        "page_number": 87,
        "heading_path": ["Liquidity and Capital Resources"],
        "chunk_strategy": "section_table",
        "chunk_type": "text"
      }
    }
  ],
  "request_id": "req_..."
}
```

**Behavior:**
- Tenant filter (`tenant_id == X-Tenant-ID`) is **always** added.
  Use the helper lifted from `src/pipelines/rag_query.py:21-35` (see
  refactor item 1).
- Embedding, vector store, retriever, optional reranker built once
  by the lifespan; reused per request.
- `score` semantics per `apis_design.md` § 4.2 — relative ordering,
  not a probability.

**Errors:** `400 invalid_request`, `422 validation_error`,
`503 retrieval_not_configured` if `base_config.embedding`,
`vector_store`, or `retrieval` is `None`.

---

## 6. Implementation steps (in order)

Each step lands as its own commit. Tests are required where noted.

### Step 1 — Dependencies + project script

**Change:** `pyproject.toml`.

- Add deps: `fastapi`, `uvicorn[standard]`, `python-multipart`, `python-ulid`.
- Add script: `[project.scripts] rag-api = "src.api.main:run"` so
  `uv run rag-api` invokes uvicorn programmatically.

**Verify:** `uv sync` + `uv run rag-api --help` succeeds (after
step 5 lands; step 1 is just deps).

### Step 2 — `ApiSettings` (`src/api/config.py`)

Per § 3.1. Unit test: defaults round-trip; env override changes a
field (`RAG_API_MAX_UPLOAD_MB=10` → 10).

### Step 3 — Schema + registry (`src/api/schema.sql`, `src/api/registry.py`)

- DDL per § 4.1.
- Functions in `src/api/registry.py`:

  ```python
  def init_db(db_path: Path) -> None: ...
  def open_connection(db_path: Path) -> sqlite3.Connection: ...   # WAL mode

  def insert_document(conn, *, id, tenant_id, name, mime, size_bytes,
                      file_path, external_id, metadata) -> DocumentRow: ...
  def get_document(conn, *, tenant_id, document_id) -> DocumentRow | None: ...
  def update_status(conn, *, document_id, status, error=None,
                    chunk_count=None, run_id=None, collection=None,
                    progress_pct=None) -> None: ...
  ```

`DocumentRow` is a Pydantic model that mirrors the table. Timestamps
written/read as ISO-8601 UTC strings with millisecond precision.

**Tests** (`tests/unit/api/test_registry.py`):
- Insert + read round-trip, including `metadata_json` parse.
- `update_status` walks every transition listed in `database.md` § 2.4.
- `get_document` returns `None` for a missing id.
- Tenant scoping: a row inserted under tenant A is invisible to tenant B.

### Step 4 — Storage helper (`src/api/storage.py`)

```python
async def stage_upload(
    file: UploadFile,
    *,
    tenant_id: str,
    document_id: str,
    upload_dir: Path,
    max_bytes: int,
) -> StagedUpload: ...

class StagedUpload(BaseModel):
    path: Path
    name: str
    mime: str
    size_bytes: int
```

Behaviour:
- Sanitize `file.filename`: strip path separators, NUL, leading dots;
  fall back to `document_id` if empty.
- Stream in 1 MB chunks; abort + delete partial file when
  `size_bytes > max_bytes` (raise `PayloadTooLarge`).
- Validate MIME (PDF / DOCX whitelist; `.pdf` / `.docx` extension
  fallback) before opening the file. Raise `UnsupportedMediaType`.

**Tests** (`tests/unit/api/test_storage.py`):
- Happy path: PDF saved at expected path, returns the right metadata.
- Filename sanitisation: `../etc/passwd.pdf` lands as `etc_passwd.pdf`
  (or whatever sanitiser policy we settle on — pick one and lock it).
- Oversize file raises `PayloadTooLarge` and removes the partial file.
- Wrong MIME raises `UnsupportedMediaType`.

### Step 5 — App skeleton (`src/api/main.py`)

```python
def create_app() -> FastAPI:
    app = FastAPI(title="rag-ir-v2 API", version="1.0.0")
    app.router.add_api_route(...)  # via routes module
    return app

def run() -> None:
    """`rag-api` entry point — uvicorn runner."""
    import uvicorn
    uvicorn.run("src.api.main:create_app",
                factory=True,
                host="0.0.0.0", port=8000, reload=False)
```

Lifespan responsibilities:
1. Load `ApiSettings`.
2. `init_db(api_settings.db_path)`.
3. `api_settings.upload_dir.mkdir(parents=True, exist_ok=True)`.
4. Load base `AppConfig` from `RAG_API_BASE_CONFIG`. Validate it
   (`load_rag_config` already does Pydantic validation; failure
   propagates as a fatal startup error).
5. Pin `api_settings`, `settings`, `base_config`, `retrieval=None` on
   `app.state`.

Middleware:
- `request_id`: read `X-Request-ID` header or generate one
  (`req_<ULID>`), stash on `request.state`, echo on response. Used in
  the error envelope.
- Error envelope: catch `HTTPException`, return the
  `{ "error": { "code": ..., "message": ..., "request_id": ... } }`
  shape from `apis_design.md` § 2.7.

**Verify:** `uv run rag-api` boots, `GET /v1/openapi.json` returns
the (currently empty) spec.

### Step 6 — Pipelines refactor (item 1 + 2)

Land before step 7 so the route handlers can lean on the lifted
helpers.

**Refactor 1.** Lift `_apply_pipeline_filter` from
`src/pipelines/rag_query.py:21-35` into `src/pipelines/helpers.py` as
`apply_pipeline_filter(retrieval_config, *, tenant_id, doc_ids)`.
Update both call sites in `rag_query.py`. No behaviour change; one
unit test guards the lift.

**Refactor 2.** `run_retrieval` (`src/pipelines/helpers.py:122`) and
`run_rag_query` already accept enough to be reused; we do **not**
need a `Settings` parameter for retrieval — that refactor is for
Phase 2. Defer.

### Step 7 — `POST /v1/documents` route + `services/ingest.py`

**Route handler** (`src/api/routes/documents.py`):
1. Parse multipart, validate metadata JSON shape.
2. Generate `document_id = "doc_" + ULID`.
3. `stage_upload(...)`.
4. `insert_document(...)`.
5. `background_tasks.add_task(run_ingest_for_document, ...)`.
6. Return `202 DocumentResponse`.

**Service** (`src/api/services/ingest.py`):

```python
def run_ingest_for_document(
    document_id: str,
    tenant_id: str,
    db_path: Path,
    base_config: AppConfig,
    settings: Settings,
) -> None:
    """Background task body. Opens its own SQLite connection."""
    with open_connection(db_path) as conn:
        row = get_document(conn, tenant_id=tenant_id, document_id=document_id)
        if row is None:
            logger.error("ingest job: row missing"); return

        cfg = clone_for_ingest(base_config, row)

        def on_event(ev: IngestEvent) -> None:
            ... # status + progress per database.md § 2.5

        try:
            result = run_ingest_pipeline(IngestRequest(
                config=cfg,
                output_dir=run_dir(api_settings, document_id),
                settings=settings,
                on_event=on_event,
                strict=False,
            ))
        except Exception as exc:
            update_status(conn, document_id=document_id,
                          status="failed", error=str(exc))
            return

        if result.errors:
            update_status(conn, document_id=document_id, status="failed",
                          error="; ".join(f"{e.stage}:{e.error}" for e in result.errors))
            return

        update_status(conn, document_id=document_id, status="ready",
                      progress_pct=100,
                      chunk_count=result.indexing.chunk_count if result.indexing else 0,
                      run_id=result.run_id,
                      collection=result.collection_name)
```

`clone_for_ingest` per `system.md` § 4.2: deep-copy `base_config`,
overwrite `pipeline.tenant_id`, replace `sources` with the staged
upload, set `pipeline.doc_ids = []`.

**Tests** (`tests/unit/api/test_documents.py`):
- Happy path: tiny PDF fixture (reuse smallest from
  `tests/unit/pipelines/`). Assert 202 → background task runs →
  status walks `pending → parsing → chunking → indexing → ready` →
  Qdrant has chunks queryable by `(tenant_id, doc_id)`.
- Failure path: corrupt PDF → status ends `failed`, `error`
  populated, no Qdrant chunks for that `doc_id`.
- Validation: missing file → 400; oversize → 413; wrong MIME → 415;
  malformed metadata JSON → 400.
- Tenant scoping: upload under tenant A; tenant B cannot see the row.

### Step 8 — `GET /v1/documents/{document_id}` route

Straight registry lookup. Project `metadata_json` → `metadata` (parse
JSON), shape `DocumentResponse`.

**Tests:**
- 404 for unknown id.
- 200 with full payload for an existing row.
- Cross-tenant access returns 404 (do not leak existence).

### Step 9 — Vector-store `scroll` extension (refactor 3)

Add `scroll(filter, limit, cursor)` to `BaseVectorStore`
(`src/core/vector_store/base.py`). Implement on Qdrant and Chroma.
Cursor is base64(`{"o": "<offset>"}`); decoded server-side. Returns
`(chunks, next_cursor)` where `next_cursor is None` when exhausted.

**Tests:**
- Qdrant in-memory: index 5 chunks, page with `limit=2`, walk to
  `next_cursor=None`, assert all 5 returned exactly once.
- Filter scoping: chunks under tenant A's `doc_id` are not returned
  when scrolling under tenant B.

### Step 10 — `GET /v1/documents/{document_id}/chunks` route

Wire `scroll(...)` with filter `{"tenant_id": X, "doc_id": id}`.
Paginate per § 5.3. Project field names. Order by `chunk_index ASC`
(Qdrant's scroll order is insertion; we sort the page client-side
by `chunk_index` before responding to keep the contract honest even
if Qdrant changes scroll order).

**Tests:**
- 404 for unknown doc id; 409 while not `ready`.
- 3-chunk doc with `page_size=2`: first call returns 2 + cursor,
  second returns 1 + `next_cursor=null`.
- Field renames present (`id`, `document_id`, `index`, `text`).

### Step 11 — `POST /v1/retrievals` + `services/retrieval.py`

**Service:** the `RetrievalService` shape from `system.md` § 5.4.
Lazy build behind `threading.Lock`. Calls `apply_pipeline_filter`
(refactor 1) with the request tenant and request document_ids.

**Filter parser (Phase 1 subset, `src/api/filters.py`).** Only
`document_id` is supported, only `$eq` (scalar) and `$in` (array).
Anything else → `400 invalid_request`. The Mongo-style operator
expansion for the rest of the column space is Phase 2 work.

**Tests** (`tests/unit/api/test_retrievals.py`):
- Tenant filter applied (chunks from another tenant excluded).
- `document_id $in [a,b]` filter applied.
- `rerank=False` skips reranker; `rerank=True` invokes it.
- `top_k` respected.
- Bad filter shape (`$gt` on `document_id`) → 400 with
  `code=invalid_request`.

### Step 12 — Documentation + `make api`

- Update `CLAUDE.md`'s "CLI Entry Point" section: add an "HTTP API
  (Phase 1)" subsection that points to `sub_plans/api/phase1.md`.
- Add `docs/api.md`: curl examples for the four endpoints + the
  upload→poll→retrieve flow from `apis_design.md` § 9.1.
- `Makefile` target:

  ```makefile
  api:
  	RAG_API_BASE_CONFIG=configs/rag-ir-mvp3.yml \
  	uv run uvicorn src.api.main:create_app --factory --reload \
  	  --host 0.0.0.0 --port 8000
  ```

  Convenience wrapper for the dev loop. Production uses `rag-api`.

> **— END OF PHASE 1 —**
> The API runs end-to-end on a single host. Internal demos and the
> dev loop are unblocked. **Do not deploy this build anywhere
> external traffic can reach it.** Phase 2 backlog
> (`docs/sub-plans/api-endpoints-plan.md` § Production hardening)
> must close first — items P2-1 through P2-6 are blocking.

---

## 7. Refactor checklist

| # | Change | File(s) | When |
|---|---|---|---|
| 1 | Lift `_apply_pipeline_filter` → `src/pipelines/helpers.py:apply_pipeline_filter`. | `src/pipelines/rag_query.py`, `src/pipelines/helpers.py` | Step 6 |
| 2 | Add `BaseVectorStore.scroll(filter, limit, cursor)`; implement on Qdrant + Chroma. | `src/core/vector_store/base.py`, `src/core/vector_store/qdrant.py`, `src/core/vector_store/chroma.py` | Step 9 |

Both refactors land with their own unit tests **before** the route
handler that consumes them. Item 2 is the larger one — it adds an
abstract method, so every vector-store implementation must update.
Chroma's API has equivalent `Collection.get(where=..., limit=...,
offset=...)` — fabricate an integer-offset cursor and accept the
well-known caveat that an inserted point can shift the page (fine for
a list-chunks endpoint that runs on `ready` documents whose chunk set
is frozen).

---

## 8. Acceptance checklist

Before declaring Phase 1 done, all of the following must hold.

**Functional**
- [ ] `uv run rag-api` boots in < 5 s on a clean checkout.
- [ ] Uploading the smallest PDF in `tests/unit/pipelines/` flows
      `pending → parsing → chunking → indexing → ready` in
      < 60 s on a developer laptop.
- [ ] `GET /v1/documents/{id}` reflects every transition.
- [ ] `GET /v1/documents/{id}/chunks` paginates correctly across
      a 3-chunk fixture with `page_size=2`.
- [ ] `POST /v1/retrievals` returns chunks for the just-indexed doc;
      `filter.document_id` scopes results.
- [ ] `X-Tenant-ID` isolates rows: tenant B cannot see tenant A's
      documents on any of the four endpoints.

**Failure modes**
- [ ] Corrupt PDF → status `failed`, `error` populated, no Qdrant
      chunks for that `doc_id`.
- [ ] Oversize file → 413; wrong MIME → 415; bad metadata JSON → 400;
      bad filter operator → 400. All return the standard error
      envelope with a `request_id`.

**Code quality**
- [ ] `make lint` passes.
- [ ] `make unit-test` passes, including the new `tests/unit/api/`
      suite.
- [ ] `make check` (lint + compileall) passes.
- [ ] `git diff` against `main` is contained to `src/api/**`,
      `tests/unit/api/**`, the two refactor surfaces in
      `src/pipelines/` and `src/core/vector_store/`, plus
      `pyproject.toml`, `Makefile`, `.gitignore`, `CLAUDE.md`,
      `docs/api.md`.

**Documentation**
- [ ] `CLAUDE.md` references the new HTTP API.
- [ ] `docs/api.md` has curl examples for all four endpoints.
- [ ] `sub_plans/api/{phase1,apis_design,system,database}.md` agree
      on field names. (Add a sanity test
      `tests/unit/api/test_openapi_shapes.py` that asserts the
      generated OpenAPI matches the documented `DocumentResponse`,
      `ChunksPage`, `RetrievalRequest`, `RetrievalResponse`.)

---

## 9. Estimated effort

| Step | Description | Estimate |
|---|---|---|
| 1 | Deps + script | 0.25 h |
| 2 | `ApiSettings` + tests | 0.5 h |
| 3 | Schema + registry + tests | 1.5 h |
| 4 | Storage helper + tests | 1 h |
| 5 | App skeleton + lifespan + middleware | 1.5 h |
| 6 | Pipelines refactor 1 + test | 0.5 h |
| 7 | `POST /v1/documents` + ingest service + tests | 3 h |
| 8 | `GET /v1/documents/{id}` + tests | 0.5 h |
| 9 | Vector-store `scroll` + tests | 2 h |
| 10 | `GET /v1/documents/{id}/chunks` + tests | 1 h |
| 11 | `POST /v1/retrievals` + retrieval service + filter parser + tests | 2.5 h |
| 12 | Docs + `make api` | 0.5 h |
| | **Total** | **~14.75 h** |

Roughly **two focused days** of work. Risk lands in steps 7 and 9 —
the ingest task wiring (BackgroundTasks lifecycle, event-to-status
mapping) and the Chroma `scroll` parity with Qdrant. If those hit
trouble, they bleed into a third day.

---

## 10. Known limitations (carried into Phase 2)

Documented here so they show up in code review:

- **Crash recovery.** `BackgroundTasks` runs in-process. A uvicorn
  restart while a doc is `parsing/chunking/indexing` strands it.
  Phase 2's queue + reconciliation cron closes this.
- **No rate limiting.** A misbehaving client can burn LLM spend.
- **No idempotency.** A network retry of `POST /v1/documents` creates
  a duplicate row + duplicate Qdrant chunks. Caller workaround:
  rely on `external_id` lookup before re-uploading.
- **MIME sniffing trusts the client.** libmagic-based sniffing is
  Phase 2 P2-9.
- **No metrics, no `/healthz`/`/readyz`.** Phase 2 P2-7 / P2-8.
- **Single Qdrant collection across tenants.** Multi-collection mode
  is a flag away (`vector_store.options.collection_name` is mutable
  on the cloned config) but unused in Phase 1.
- **`metadata` is registry-only.** Cannot filter retrievals by
  caller metadata yet.

Each of the above is an entry in
[`docs/sub-plans/api-endpoints-plan.md` § Production hardening](../../docs/sub-plans/api-endpoints-plan.md#production-hardening-phase-2).
