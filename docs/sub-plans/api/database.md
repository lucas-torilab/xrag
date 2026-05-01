# Database Design — `rag-ir-v2` HTTP Service

> **Companion docs.** Public contract in [`apis_design.md`](apis_design.md);
> system architecture in [`system.md`](system.md). Phase split,
> blockers, and rationale in
> [`docs/sub-plans/api-endpoints-plan.md`](../../docs/sub-plans/api-endpoints-plan.md).
>
> Two stores. The **registry** (this document) is the operational
> database that backs the HTTP API: documents, tenants, jobs,
> idempotency. The **vector store** (Qdrant) holds chunk payloads and
> embeddings — managed by `xrag/core/vector_store/qdrant.py`, not by
> this service. The two are linked by `(tenant_id, doc_id)`; nothing
> crosses the boundary except those two columns.

---

## 1. Overview

| | Phase 1 | Phase 2 |
|---|---|---|
| Driver | `sqlite3` (stdlib) | `asyncpg` |
| File / Service | `data/api/registry.db` | Postgres 15+ |
| Mode | WAL (`PRAGMA journal_mode=WAL`) | default |
| Migrations | None — DDL applied idempotently on boot | Alembic, version table |
| Process model | Single uvicorn worker; one connection per request, plus one per BackgroundTask | API pods + worker pods share a connection pool |
| Backups | None (development only) | Operator's responsibility (RDS / Cloud SQL snapshot) |

Phase 1 ships exactly **one** table: `documents`. Phase 2 grows to
five (`documents`, `tenants`, `idempotency_keys`, `partitions`,
`document_jobs`) with optional sixth (`document_audit_log`) once the
ops case appears.

The schema lives in `xrag/api/schema.sql` and is applied by `init_db`
at startup. The same file double-records as the source of truth for
this document — when the schema changes, edit `schema.sql` and update
this file in the same commit.

---

## 2. Table: `documents`

The single Phase-1 table. Stores the full lifecycle of one ingested
file.

### 2.1 SQLite DDL (Phase 1)

```sql
CREATE TABLE IF NOT EXISTS documents (
    -- identity
    id              TEXT PRIMARY KEY,            -- "doc_" + 26-char ULID
    tenant_id       TEXT NOT NULL,
    partition       TEXT NOT NULL DEFAULT 'default',
    external_id     TEXT,                        -- caller-supplied; nullable

    -- file metadata
    name            TEXT NOT NULL,               -- display name (≤ 255)
    mime            TEXT NOT NULL,
    size_bytes      INTEGER NOT NULL,
    file_path       TEXT NOT NULL,               -- staged upload path
    content_hash    TEXT,                        -- sha256 hex (Phase 2 enforces uniqueness)

    -- lifecycle
    status          TEXT NOT NULL CHECK (status IN
                      ('pending','parsing','chunking','indexing','ready','failed')),
    progress_pct    INTEGER NOT NULL DEFAULT 0
                      CHECK (progress_pct BETWEEN 0 AND 100),
    error           TEXT,                        -- when status = 'failed'
    chunk_count     INTEGER NOT NULL DEFAULT 0,
    retry_count     INTEGER NOT NULL DEFAULT 0,

    -- pipeline cross-refs (set once status = 'ready')
    run_id          TEXT,                        -- ingest pipeline run id
    collection      TEXT,                        -- Qdrant collection_name

    -- caller payload
    metadata_json   TEXT NOT NULL DEFAULT '{}',

    -- timestamps (ISO 8601 UTC, ms precision)
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_documents_tenant_created
    ON documents(tenant_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_documents_tenant_external
    ON documents(tenant_id, external_id)
    WHERE external_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_documents_tenant_status
    ON documents(tenant_id, status);
```

`PRAGMA journal_mode=WAL` is set on every connection at open time
(WAL is per-database, but `journal_mode` is per-connection). Two
indexes only: list-by-recent (`tenant_id, created_at DESC`), find-by-
external-id (`tenant_id, external_id`), and a status filter for the
reconciliation job in Phase 2.

### 2.2 Postgres DDL (Phase 2)

```sql
CREATE TABLE documents (
    id              TEXT PRIMARY KEY,            -- "doc_" + ULID
    tenant_id       TEXT NOT NULL REFERENCES tenants(id) ON DELETE RESTRICT,
    partition       TEXT NOT NULL DEFAULT 'default',
    external_id     TEXT,

    name            TEXT NOT NULL,
    mime            TEXT NOT NULL,
    size_bytes      BIGINT NOT NULL,
    file_path       TEXT NOT NULL,               -- s3://bucket/key
    content_hash    TEXT,

    status          TEXT NOT NULL
                      CHECK (status IN
                        ('pending','parsing','chunking','indexing','ready','failed')),
    progress_pct    SMALLINT NOT NULL DEFAULT 0
                      CHECK (progress_pct BETWEEN 0 AND 100),
    error           TEXT,
    chunk_count     INTEGER NOT NULL DEFAULT 0,
    retry_count     SMALLINT NOT NULL DEFAULT 0,

    run_id          TEXT,
    collection      TEXT,

    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,

    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_documents_tenant_created
    ON documents(tenant_id, created_at DESC, id DESC);

CREATE UNIQUE INDEX uq_documents_tenant_external
    ON documents(tenant_id, external_id)
    WHERE external_id IS NOT NULL;

CREATE UNIQUE INDEX uq_documents_tenant_content
    ON documents(tenant_id, content_hash)
    WHERE content_hash IS NOT NULL;

CREATE INDEX idx_documents_status
    ON documents(status, updated_at)
    WHERE status IN ('parsing','chunking','indexing','pending');

CREATE INDEX idx_documents_metadata_gin
    ON documents USING GIN (metadata);
```

Phase-2 changes worth flagging:

- `metadata_json TEXT` → `metadata JSONB` (queryable with operators).
- ISO TEXT timestamps → `TIMESTAMPTZ` (server-side `now()` defaults).
- `(tenant_id, content_hash)` becomes a unique index → enforces
  content-hash dedup at the database level.
- A partial index on the in-flight statuses powers the Phase-2
  reconciliation cron without scanning ready/failed rows.
- A GIN index on `metadata` powers Mongo-style filter expressions on
  `GET /v1/documents`.

### 2.3 Column rationale

| Column | Why |
|---|---|
| `id` | Public-facing. Sortable for cursor pagination. Caller-quotable. |
| `tenant_id` | Filter / partition key. Always present in `WHERE` for non-admin queries. |
| `partition` | Phase-2 sub-tenant slicing. Defaults to `default` so Phase-1 rows match Phase-2 reads. |
| `external_id` | Caller dedup hook — they look up by their own id, not ours. Nullable so simple uploads do not pay an index hit. |
| `name`, `mime`, `size_bytes` | Returned in `DocumentResponse`. |
| `file_path` | The pipeline needs the staged upload to re-read at parse time and (later) at retry time. |
| `content_hash` | Idempotency layer two — see [§ 7.2](#72-content-hash). |
| `status`, `progress_pct`, `error` | Polling UX. The status enum and transitions are the contract; clients code against them. |
| `chunk_count` | Lets a UI show "indexed N chunks" without a vector-store round trip. |
| `retry_count` | Bounds the Phase-2 retry endpoint. |
| `run_id`, `collection` | Cross-references back into the pipeline's artifact dir + Qdrant collection. Useful for admin debugging (re-run an eval against the same collection). |
| `metadata_json` / `metadata` | Caller blob. Phase-1 not propagated into chunks; Phase-2 propagates (master plan future work). |
| `created_at`, `updated_at` | Audit + sort. |

`updated_at` is bumped by application code on every UPDATE. Phase 2
adds a Postgres trigger to bump it server-side as a safety net, but
the application is the source of truth.

### 2.4 Status state machine

```
                    ┌─────────────────┐
                    │     pending     │
                    └────────┬────────┘
                             │ stage_started(parser)
                             ▼
                    ┌─────────────────┐
                    │     parsing     │ ◀─ stage_started(preprocess) (no row change)
                    └────────┬────────┘
                             │ stage_started(chunk)
                             ▼
                    ┌─────────────────┐
                    │    chunking     │
                    └────────┬────────┘
                             │ stage_started(index)
                             ▼
                    ┌─────────────────┐         ┌──────────────────────┐
                    │    indexing     │ ──────▶ │  stage_completed +   │
                    └────────┬────────┘         │  pipeline returned   │
                             │                  └──────────┬───────────┘
                             │                             │
                             │  any exception or           │
                             │  source_failed              ▼
                             ▼                  ┌─────────────────┐
                    ┌─────────────────┐         │      ready      │
                    │     failed      │         └─────────────────┘
                    └────────┬────────┘
                             │ POST /v1/documents/{id}:retry  (Phase 2,
                             │ retry_count < 3)
                             ▼
                    ┌─────────────────┐
                    │     pending     │  (retry_count += 1)
                    └─────────────────┘
```

Invariants — enforced in code (`xrag/api/registry.py:update_status`)
rather than in the DB:

- A row never moves backwards through `pending → parsing → chunking →
  indexing → ready` except via the explicit retry path (which resets
  to `pending` and bumps `retry_count`).
- `error` is set **iff** `status = 'failed'`. We clear it on retry.
- `chunk_count`, `run_id`, `collection` are set **only** on the
  `→ ready` transition.

### 2.5 Lifecycle events

| Trigger | SQL |
|---|---|
| `POST /v1/documents` | `INSERT ... VALUES (..., 'pending', ...)` — see § 2.6 |
| `IngestEvent.stage_started(parser)` | `UPDATE documents SET status='parsing', progress_pct=10, updated_at=? WHERE id=? AND tenant_id=?` |
| `... .stage_started(chunk)` | `UPDATE ... SET status='chunking', progress_pct=50, ...` |
| `... .stage_started(index)` | `UPDATE ... SET status='indexing', progress_pct=70, ...` |
| `IngestEvent.progress_tick` | `UPDATE ... SET progress_pct=?, ...` (clamped 70..100 for indexing) |
| pipeline returns successfully | `UPDATE ... SET status='ready', progress_pct=100, chunk_count=?, run_id=?, collection=?, updated_at=?` |
| pipeline raises | `UPDATE ... SET status='failed', error=?, updated_at=?` |
| `POST /v1/documents/{id}:retry` | `UPDATE ... SET status='pending', error=NULL, progress_pct=0, retry_count=retry_count+1, updated_at=? WHERE retry_count < 3` |

### 2.6 Sample insert

```sql
INSERT INTO documents (
    id, tenant_id, partition, external_id, name, mime, size_bytes,
    file_path, content_hash, status, progress_pct, metadata_json,
    created_at, updated_at
) VALUES (
    :id, :tenant_id, :partition, :external_id, :name, :mime, :size_bytes,
    :file_path, :content_hash, 'pending', 0, :metadata_json,
    :created_at, :updated_at
);
```

All accessors live in `xrag/api/registry.py`; routes never hand-write
SQL.

---

## 3. Table: `partitions` (Phase 2)

Optional logical slices inside one tenant. Default partition
`default` is auto-created when a tenant is created and cannot be
deleted.

```sql
CREATE TABLE partitions (
    id          TEXT NOT NULL,
    tenant_id   TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, id),
    CHECK (id ~ '^[a-z0-9_-]{1,64}$')
);
```

`(tenant_id, id)` is the natural key — partition names are scoped to
a tenant. The `CHECK` enforces the same regex used by the auth
middleware so a tenant cannot smuggle disallowed characters past
validation.

`DELETE` refuses if any `documents` reference the partition — handled
in code, not via FK ON DELETE (we want a clean 409, not a foreign-key
violation):

```sql
SELECT 1 FROM documents
WHERE tenant_id = :tenant_id AND partition = :partition_id
LIMIT 1;
```

---

## 4. Table: `tenants` (Phase 2)

Stores hashed API keys plus tenant-scoped quotas.

```sql
CREATE TABLE tenants (
    id              TEXT PRIMARY KEY
                       CHECK (id ~ '^[a-z0-9_-]{1,64}$'),
    key_hash        TEXT NOT NULL,                  -- argon2id
    key_prefix      TEXT NOT NULL,                  -- first 8 chars of plaintext, for log redaction
    quota_uploads_per_min      INTEGER NOT NULL DEFAULT 10,
    quota_retrievals_per_min   INTEGER NOT NULL DEFAULT 100,
    quota_max_storage_bytes    BIGINT  NOT NULL DEFAULT 10737418240,   -- 10 GB
    disabled_at     TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_tenants_active
    ON tenants(id) WHERE disabled_at IS NULL;
```

### 4.1 Key issuance

Admin command `rag-api create-tenant <id>` (Phase 2):

1. Validate `id` against the regex.
2. Generate 32 random bytes; encode as `rk_live_<base32>` (44 chars).
3. Hash with `argon2id` (default `argon2-cffi` parameters); store hash
   + first 8 plaintext chars + tenant id.
4. Print the **plaintext** key once. Refuse to retrieve it later.
5. Auto-create the `default` partition for that tenant.

### 4.2 Auth flow

Middleware (Phase 2):

1. Read `Authorization: Bearer <key>`. If absent → `401 unauthenticated`.
2. Look up by `key_prefix` (indexed). Verify hash with `argon2id.verify`.
   If no match → `401`.
3. If `disabled_at IS NOT NULL` → `401`.
4. Stash `tenant_id` on `request.state`. Reject any inbound
   `X-Tenant-ID` header — clients on Phase-1 contracts must upgrade.

The hash verification cost (~30 ms) is amortised by an LRU cache of
`(key_prefix, hash) → tenant_id` for 5 minutes; the cache key is the
prefix + a SHA-256 of the bearer token to avoid a timing oracle.

---

## 5. Table: `idempotency_keys` (Phase 2)

Stripe-style. Deduplicates retries on `POST /v1/documents` and
`POST /v1/generations`.

```sql
CREATE TABLE idempotency_keys (
    tenant_id     TEXT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    key           TEXT NOT NULL,
    request_hash  TEXT NOT NULL,                    -- sha256(canonical request body)
    response_code INTEGER NOT NULL,
    response_body BYTEA NOT NULL,                   -- gzipped JSON
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at    TIMESTAMPTZ NOT NULL,             -- created_at + 24h
    PRIMARY KEY (tenant_id, key)
);

CREATE INDEX idx_idempotency_expires
    ON idempotency_keys(expires_at);
```

Behaviour:

- First request with a fresh `Idempotency-Key`: process, store the
  serialized response, return.
- Second request with the **same key + same `request_hash`**: replay
  the stored response (same status code, same body).
- Same key + **different** `request_hash`: return `409 idempotency_key_reuse`.
- Garbage collection: `DELETE FROM idempotency_keys WHERE expires_at <
  now()` runs from the Phase-2 reconciliation cron (master plan P2-14
  is the same cron lane).

---

## 6. Table: `document_jobs` (Phase 2)

Backs the Arq queue with durable state. Arq itself uses Redis, but we
keep a row-per-job in Postgres so reconciliation can detect stranded
jobs, count retries, and answer the "how many docs are stuck" admin
question without reaching into Redis.

```sql
CREATE TABLE document_jobs (
    document_id    TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    attempt        SMALLINT NOT NULL DEFAULT 1,
    status         TEXT NOT NULL
                     CHECK (status IN ('queued','running','succeeded','failed','stranded')),
    queued_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at     TIMESTAMPTZ,
    finished_at    TIMESTAMPTZ,
    leased_until   TIMESTAMPTZ,                     -- worker heartbeat horizon
    worker_id      TEXT,
    error          TEXT,
    PRIMARY KEY (document_id, attempt)
);

CREATE INDEX idx_jobs_running_lease
    ON document_jobs(leased_until)
    WHERE status = 'running';
```

The reconciliation cron (Phase 2 P2-14) finds rows where
`status = 'running' AND leased_until < now() - interval '5 minutes'`,
marks them `stranded`, and updates the parent `documents.status` to
`failed` with `error = 'worker stranded'`. This is belt-and-braces
against Arq dropping a job; Arq's own retry settings handle the
common case.

---

## 7. Idempotency

### 7.1 `Idempotency-Key` header

Per [§ 5](#5-table-idempotency_keys-phase-2). Caller-driven; opt-in.

### 7.2 Content hash

Belt-and-braces. Even without an `Idempotency-Key`, a duplicate
upload of the same file by the same tenant is rejected:

- On `POST /v1/documents`: stream the file to disk while computing
  `sha256`. Once written, look up `(tenant_id, content_hash)`.
- If a row exists with `status IN ('ready','indexing','chunking',
  'parsing','pending')` → `409 document_already_exists` with the
  existing `id`. Override with `?force=true`.
- If a row exists in `failed` → no conflict, allow the new upload
  (different file path, new id; the failed row is left for audit).

The unique index `uq_documents_tenant_content` makes this a `INSERT ON
CONFLICT` instead of a separate `SELECT` round trip.

---

## 8. Concurrency

### 8.1 Phase 1 (SQLite WAL)

WAL mode lets readers and one writer make progress without blocking
each other. The two writers we have are:

1. **Route handler** — short transactions: `INSERT` on upload,
   `SELECT` on get/list/chunks.
2. **Background task** — long-running task that does many small
   `UPDATE` writes (one per `IngestEvent`).

Because each background task targets a different `documents.id`, write
contention between concurrent ingests is bounded to the `documents`
B-tree itself. With WAL that is benign; benchmarks of WAL concurrent
update on a single table show milliseconds of contention up to ~50
concurrent uploaders, which is far above Phase-1 capacity.

**Connection rules:**

- One `sqlite3.Connection` **per request**, opened in the
  FastAPI dependency, closed on response. SQLite connections are not
  thread-safe; this is the safest default.
- Background tasks open their **own** connection on entry, closed on
  exit. They never share a connection with a request handler.
- `init_db` runs once at startup and is idempotent (`CREATE TABLE IF
  NOT EXISTS`, `CREATE INDEX IF NOT EXISTS`).

### 8.2 Phase 2 (Postgres)

- One `asyncpg` pool per process; `max_size = workers × concurrency`.
- Default isolation `READ COMMITTED` is fine — every contended
  transition is `UPDATE WHERE id = ?`, which is a single-row lock.
- The reconciliation cron uses `SELECT ... FOR UPDATE SKIP LOCKED`
  to avoid stepping on the worker that is actively running the job.

---

## 9. Filtering: registry vs vector store

Two filter targets, one syntax. The translator in
`xrag/api/filters.py` (see [`system.md` § 5.3](system.md#53-filter-translation))
splits a Mongo-style filter into:

- A registry-side `WHERE` fragment for `GET /v1/documents` — operates
  on columns and on `metadata_json` keys (Phase 1 uses
  `json_extract(metadata_json, '$.key')`; Phase 2 uses `metadata @>
  ...` and `metadata->>'key'`).
- A vector-store-side payload `Filter` for `POST /v1/retrievals` —
  operates on chunk payload fields. Phase 1: `tenant_id` and
  `doc_id` only (matches today's chunk payload). Phase 2: includes
  metadata once it is propagated.

Both targets answer the same JSON syntax, so a caller never needs to
think about whether the field they are filtering lives on the row or
on the chunk. The translator returns a clear 400 if a filter
references a field that exists on neither side.

---

## 10. Migrations

### 10.1 Phase 1

Drop and recreate. The schema lives in `xrag/api/schema.sql` and is
applied with `CREATE ... IF NOT EXISTS`. A schema change during
development is a `rm data/api/registry.db` away. We are not promising
data durability across schema versions yet.

### 10.2 Phase 2

Alembic. The first migration `0001_initial.py` reproduces the
Postgres DDL from § 2.2, § 3, § 4, § 5, § 6. Subsequent migrations
are generated with `alembic revision --autogenerate` and reviewed by
hand.

A `schema_versions` table records the version applied; the API checks
on boot and refuses to start if the schema is older than the code.

### 10.3 SQLite → Postgres cutover

One-shot migration script `scripts/api/sqlite_to_postgres.py`:

1. Open both databases in read-only / writeable modes.
2. Read each row from SQLite, convert types
   (TEXT timestamps → `TIMESTAMPTZ` via `dateutil.isoparse`,
   `metadata_json` → `JSONB` via `json.loads`).
3. `INSERT INTO documents ...` in Postgres in chunks of 1000.
4. Verify counts match. Print a diff summary.

This is a one-time operation; we keep the script in tree as a hedge
for staging dry-runs.

---

## 11. Retention

### 11.1 What we keep

- **`documents` rows**: kept indefinitely. They are small (~1 KB
  each) and a list of "what was ingested" is the operational record.
- **Staged uploads** (`data/api/uploads/...`): kept indefinitely in
  Phase 1 (cheap, enables manual re-ingest on a failed row). Phase 2
  policy: object-storage lifecycle rule transitions to colder tier
  after 30 days, deletes after 365 days.
- **Vector store chunks**: kept until the document is `DELETE`d via
  the API.

### 11.2 What we delete

- **`idempotency_keys`** older than `expires_at` (24h after creation).
- **`document_jobs`** with terminal status (`succeeded`, `failed`,
  `stranded`) older than 30 days. Audit interest is captured by the
  parent `documents` row.

### 11.3 What we never delete

- **`tenants`** with `disabled_at` set are kept for audit. Hard
  delete only via DBA action; an API call disables, not deletes.

---

## 12. ER diagram

```
                                 ┌──────────────────┐
                                 │     tenants      │  (Phase 2)
                                 │ id (pk)          │
                                 └────────┬─────────┘
                                          │ 1
                                          │
                                          │ N
                ┌─────────────────────────┴─────────────────────────────────┐
                │                         │                                 │
                │ N                       │ N                               │ N
        ┌───────▼──────┐         ┌────────▼─────────┐              ┌────────▼─────────┐
        │  documents   │   ◀────▶│ idempotency_keys │              │   partitions     │
        │ id (pk)      │         │ (tenant_id, key) │              │ (tenant_id, id)  │
        │ tenant_id    │         └──────────────────┘              └──────────────────┘
        │ partition    │                  ▲                                 ▲
        │ ...          │                  │                                 │
        └──────┬───────┘                  │ idem-key dedup → existing doc   │ partition lookup
               │ 1                        │                                 │
               │                          │                                 │
               │ N                        │                                 │
        ┌──────▼─────────┐                │                                 │
        │ document_jobs  │  (Phase 2 — Arq durable state)                   │
        │ document_id    │                                                  │
        │ attempt (pk)   │                                                  │
        └────────────────┘                                                  │
               │                                                            │
               │ doc_id, tenant_id (+ partition Phase 2)                    │
               ▼                                                            │
        ┌──────────────────────────────────────────────────────┐            │
        │ Qdrant (external — chunks payload)                   │◀───────────┘
        │ payload: {tenant_id, doc_id, chunk_id, ...}          │
        │ point id: uuid5(NAMESPACE, chunk_id)                 │
        └──────────────────────────────────────────────────────┘
```

The vector store is **outside** the registry's relational model. Its
only foreign keys are the payload-stamped `tenant_id` and `doc_id`
strings. There is no DB-enforced referential integrity between
Qdrant and Postgres; the application keeps them in sync (delete a
document → scrub by filter; ingest succeeds → set `chunk_count` and
`collection` on the row).

---

## 13. Open questions

- **Soft delete for `documents`?** Today `DELETE` is a hard delete
  (row gone, file gone, chunks gone). A soft-delete column would let
  us audit "who deleted what". Decision deferred until a real
  audit ask appears.
- **Per-tenant Qdrant collections?** A flag on `ApiSettings`
  (`collection_per_tenant: bool`) is the hook; the question is when
  to flip it. Probably when one tenant exceeds ~10M chunks; smaller
  tenants share with payload filtering.
- **Should `metadata` be stored on chunks?** Phase 1 says no; the
  cost is one extra dict per chunk and a re-index of every existing
  doc when the schema changes. A migration story is the reason to
  defer; once we commit to it, we own it.
- **JSON-Schema for `metadata`?** The Pydantic `dict[str, ...]` shape
  on the API surface is permissive. A schema-per-tenant lookup
  (column on `tenants`, validated at upload) would tighten this, at
  the cost of operator workflow. Probably yes at the next major
  version.
