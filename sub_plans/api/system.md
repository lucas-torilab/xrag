# System Architecture — `rag-ir-v2` HTTP Service

> **Companion docs.** Public contract in [`apis_design.md`](apis_design.md);
> persistence layout in [`database.md`](database.md). Phase split,
> blockers, and rationale in
> [`docs/sub-plans/api-endpoints-plan.md`](../../docs/sub-plans/api-endpoints-plan.md).
>
> This document covers everything inside the box: process layout,
> module wiring, request flow, config resolution, the retrieval
> singleton, the ingest worker, security boundaries, and the
> Phase 1 → Phase 2 deployment cutover.

---

## 1. High-level shape

The service is a thin FastAPI app that wraps two existing library
entry points:

- `run_ingest_pipeline` (`src/pipelines/ingest.py:45`) — parser →
  preprocess → chunk → index. Sync. Emits `IngestEvent` callbacks.
- `run_retrieval` (`src/pipelines/helpers.py:122-160`) and
  `run_rag_query` (`src/pipelines/rag_query.py:38`) — retrieve and
  optionally generate.

Phase 1 keeps everything in one process and uses
`fastapi.BackgroundTasks` for the async ingest. Phase 2 splits into
**API** + **worker** processes that share Postgres + Redis + object
storage. Both phases are described below; the Phase-1 design is what
ships first and is what the master plan's implementation steps build.

---

## 2. Phase 1 component diagram

```
┌──────────────── single host (laptop / VPN-only VM) ────────────────┐
│                                                                    │
│   HTTP client                                                      │
│        │                                                           │
│        ▼                                                           │
│  ┌──────────────────────── uvicorn / FastAPI ─────────────────┐    │
│  │ src/api/main.py                                             │    │
│  │  ├─ middleware: request_id, logging, error envelope         │    │
│  │  ├─ lifespan: load AppConfig, init DB, build               │    │
│  │  │           RetrievalService (lazy)                        │    │
│  │  │                                                          │    │
│  │  ├─ routes/documents.py    POST/GET /documents              │    │
│  │  └─ routes/retrievals.py   POST /retrievals                 │    │
│  │                                                             │    │
│  │ services/ingest.py     ─ BackgroundTask runner              │    │
│  │ services/retrieval.py  ─ singleton (embed + vs + retr +    │    │
│  │                          reranker, reused across requests)  │    │
│  │ registry.py            ─ SQLite CRUD                        │    │
│  │ storage.py             ─ multipart staging on local disk    │    │
│  │ config.py              ─ ApiSettings + AppConfig loader     │    │
│  │ models.py              ─ Pydantic API DTOs                  │    │
│  └─────────────────────────────────────────────────────────────┘    │
│         │                  │                       │                │
│         ▼                  ▼                       ▼                │
│   data/api/registry.db    data/api/uploads/      Qdrant            │
│   (SQLite WAL)            {tenant}/{doc}/...     (path or :memory:)│
└────────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
                       OpenAI / Cohere (egress)
```

A single OS process, one `uvicorn` worker, one `BackgroundTasks`
threadpool. The retrieval layer is free of mutable global state past
startup; the ingest layer mutates the registry row and the staged file
only.

---

## 3. Module layout

```
src/api/
  __init__.py
  main.py                # app factory, lifespan, middleware wiring
  config.py              # ApiSettings + load_base_app_config()
  models.py              # API DTOs (DocumentResponse, ChunksPage, ...)
  registry.py            # SQLite CRUD over the documents table
  storage.py             # stage_upload(file, tenant, doc_id) -> Path
  filters.py             # filter expression -> Qdrant Filter translator
  errors.py              # error envelope + HTTPException subclasses
  schema.sql             # Phase-1 DDL (mirrored in database.md)
  routes/
    __init__.py
    documents.py
    retrievals.py
    health.py            # Phase 2: /healthz, /readyz
  services/
    __init__.py
    ingest.py            # BackgroundTask runner + event-to-row mapper
    retrieval.py         # cached RetrievalService

tests/unit/api/
  test_documents.py
  test_retrievals.py
  test_registry.py
  test_filters.py
  test_openapi_shapes.py

data/api/                # gitignored (alongside data/artifacts/)
  registry.db
  uploads/{tenant_id}/{document_id}/<original_name>
```

Same module layout the master plan calls for, with two small
additions: `filters.py` (the filter-expression translator now that
the API speaks Mongo-style operators) and `errors.py` (since we have
a uniform error envelope to emit).

---

## 4. Config resolution

The HTTP layer never invents a YAML schema. It loads one
`AppConfig` at startup and clones it per request, mutating only the
fields the caller controls.

### 4.1 Layers

| Layer | Source | When read |
|---|---|---|
| `ApiSettings` | env vars / `.env` (prefix `RAG_API_`) | Once, on import. |
| `Settings` (existing) | env vars / `.env` | Once, on import (cached via `@lru_cache`). |
| `AppConfig` (base) | `RAG_API_BASE_CONFIG` YAML — default `configs/rag-ir-mvp3.yml` | Once, in `lifespan`. Pinned on `app.state.base_config`. |

### 4.2 Per-request clone

For ingest:

```python
cfg = base_config.model_copy(deep=True)
cfg.pipeline.tenant_id = tenant_from_request
cfg.pipeline.doc_ids = []                       # one doc per request
cfg.sources = [SourceConfig(path=staged_path, doc_id=document_id)]
cfg.vector_store.options["collection_name"] = collection_for(tenant)
```

For retrieval:

```python
cfg = base_config.model_copy(deep=True)
cfg.pipeline.tenant_id = tenant_from_request
cfg.pipeline.doc_ids = req.filter_document_ids or []
```

The retrieval clone is cheap (Pydantic deep-copy), and we **must**
clone — `_apply_pipeline_filter` mutates
`retrieval_config.options["filter"]` in place
(`src/pipelines/rag_query.py:31-35`), so passing the global config
by reference would leak per-request filters across requests.

> **Why not expose every config field on the API?** The API is not
> a config builder. Operators choosing parser strategies, chunkers,
> embedding models, or retrievers do that out-of-band by editing the
> base YAML and bouncing the service. Anything else creates a
> combinatorial test surface and a security risk (an attacker
> swapping the embedding to a captive endpoint to exfiltrate text).

### 4.3 Per-tenant collection naming

Phase 1 uses one Qdrant collection across all tenants and relies on
the `tenant_id` payload filter for isolation — this is what the
existing `_apply_pipeline_filter` already does, and Qdrant's
multi-tenant index optimisation (`is_tenant=True` on the payload index,
`src/core/vector_store/qdrant.py:188-208`) makes it fast.

Phase 2 may switch to one collection per tenant (`collection_for`
returns `rag_<tenant_hash16>`) when a tenant exceeds ~10M chunks; the
hook is already there because `vector_store.options.collection_name`
is mutable on the cloned config. The decision lives behind a single
`ApiSettings.collection_per_tenant` flag.

---

## 5. Routes & services

### 5.1 Lifespan

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    api_settings = ApiSettings()                      # env vars
    settings = get_settings()                         # existing global
    base_config = load_rag_config(api_settings.base_config_path)

    init_db(api_settings.db_path)                     # creates schema if missing
    api_settings.upload_dir.mkdir(parents=True, exist_ok=True)

    app.state.api_settings = api_settings
    app.state.settings = settings
    app.state.base_config = base_config
    app.state.retrieval = None                        # built lazily on first call

    yield                                             # serve

    # nothing to tear down — Qdrant client lives in retrieval service
```

`base_config` is validated at startup. A bad YAML is a fail-fast
error — better to refuse to boot than to ship 500s.

### 5.2 Request flow — upload

```
client                FastAPI                 services.ingest         registry          worker thread
  │                      │                          │                    │                    │
  │ POST /v1/documents   │                          │                    │                    │
  │ multipart            │                          │                    │                    │
  ├─────────────────────▶│                          │                    │                    │
  │                      │ stage_upload(file)       │                    │                    │
  │                      ├─────────────────────────▶│                    │                    │
  │                      │       (path)             │                    │                    │
  │                      │◀─────────────────────────┤                    │                    │
  │                      │ insert_document(...)     │                    │                    │
  │                      ├──────────────────────────────────────────────▶│                    │
  │                      │       (DocumentRow, status=pending)           │                    │
  │                      │◀──────────────────────────────────────────────┤                    │
  │                      │ background_tasks.add_task(run_ingest_for_document, doc_id)         │
  │                      ├──────────────────────────────────────────────────────────────────▶│
  │                      │ 202 Accepted (DocumentResponse)                                    │
  │◀─────────────────────┤                                                                    │
  │                                                                                           │
  │                                                                       run_ingest_pipeline │
  │                                                                       on_event=update_row │
  │                                                              ┌────────────┘               │
  │                                                              ▼                            │
  │                                                       documents.status =                  │
  │                                                       parsing → chunking → indexing       │
  │                                                       → ready / failed                    │
```

The route handler returns as soon as the file is on disk and the row
is committed; no I/O on the hot path waits for the pipeline.

### 5.3 Filter translation

`src/api/filters.py` walks the Mongo-style filter object and emits a
Qdrant `Filter` object plus a residual SQL `WHERE` fragment for
columns that do not exist on chunk payloads (e.g. `created_at` for
list-documents). The translator is dual-use because the same operators
appear on `GET /v1/documents` (registry-side) and on `POST
/v1/retrievals` (vector-store-side).

Mapping table:

| Operator | Qdrant equivalent | SQL equivalent |
|---|---|---|
| `$eq` (scalar) | `MatchValue` in `must` | `col = ?` |
| `$ne` (scalar) | `MatchValue` in `must_not` | `col <> ?` |
| `$in` (array) | `MatchAny` in `must` | `col IN (?, ...)` |
| `$nin` (array) | `MatchAny` in `must_not` | `col NOT IN (?, ...)` |
| `$gt`, `$gte`, `$lt`, `$lte` | `Range` in `must` | `col > ?` etc. |
| `$and` | nested `must` | parenthesised `AND` |
| `$or` | `should` (with `min_should = 1`) | parenthesised `OR` |

The translator validates types upfront (e.g. `$gte` on a list value
is rejected as `400 invalid_request`) so we do not hand a malformed
filter to Qdrant or sqlite3 and get a confusing 500.

### 5.4 Retrieval service singleton

```python
class RetrievalService:
    """Lazy singleton: builds embedding + vector_store + retriever +
    optional reranker once, reuses per request.
    """

    def __init__(self, base_config: AppConfig, settings: Settings) -> None:
        self._base = base_config
        self._settings = settings
        self._embedding = build_embedding(base_config.embedding)
        self._vector_store = build_vector_store(base_config.vector_store)
        self._retriever = build_retriever(
            base_config.retrieval, self._embedding, self._vector_store
        )
        self._reranker = (
            build_reranker(base_config.retrieval.reranker)
            if base_config.retrieval.reranker is not None
            else None
        )
        if hasattr(self._retriever, "warmup"):
            self._retriever.warmup()

    def retrieve(self, *, query: str, tenant_id: str,
                 top_k: int | None, filter_obj: dict | None,
                 max_chunks_per_document: int | None,
                 rerank: bool | None) -> list[dict]:
        cfg = self._base.retrieval.model_copy(deep=True)
        cfg.options = dict(cfg.options)
        if top_k is not None:
            cfg.options["top_k"] = top_k
        cfg.options["filter"] = build_payload_filter(
            tenant_id=tenant_id,
            filter_expr=filter_obj,
        )
        rr = self._reranker if (rerank is None and cfg.effective_reranker) or rerank else None
        chunks = run_retrieval(self._retriever, rr, query, cfg)
        if max_chunks_per_document:
            chunks = trim_per_document(chunks, max_chunks_per_document)
        return chunks
```

Built once, on first hit, behind a `threading.Lock` (the
`HybridRetriever` already does the same thing for its BM25 corpus —
see `src/core/retrieval/hybrid.py:116-133`). Reasons for laziness:

- `HybridRetriever.warmup()` reads every chunk from Qdrant to build
  BM25; we want to charge that to the first retrieval, not to startup
  health checks.
- It avoids a hard fail at startup if the operator's vector store is
  unreachable from the pod (failing fast on retrieve is fine; failing
  at startup blocks the ingest path too).

### 5.5 Vector-store `scroll` extension

`GET /v1/documents/{id}/chunks` requires a **filtered + paginated**
read of the vector store; `BaseVectorStore.get_all()`
(`src/core/vector_store/base.py:48-58`) walks the entire collection
and is unsuitable. We add:

```python
class BaseVectorStore(ABC):
    @abstractmethod
    def scroll(
        self,
        *,
        filter: dict[str, Any] | None,
        limit: int,
        cursor: str | None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """Page through stored chunks under a payload filter.

        Returns the next page and an opaque cursor (None when exhausted).
        """
```

Qdrant: backed by `QdrantClient.scroll(scroll_filter=..., limit=...,
offset=...)`. Cursor is the offset returned by Qdrant, base64-encoded
JSON `{"o": "<offset>"}`.

Chroma: backed by `Collection.get(where=..., limit=..., offset=...)`
with a fabricated integer-offset cursor — Chroma has no native scroll
token, so we use offset and accept the well-known race that an
inserted point can shift the page (acceptable for a list-chunks
endpoint that runs only on `ready` documents whose chunk set is
frozen).

This is refactor item #3 in the master plan; both vector stores get
unit tests.

---

## 6. Ingest job lifecycle

The background task is a thin function:

```python
def run_ingest_for_document(
    document_id: str,
    tenant_id: str,
    base_config: AppConfig,
    api_settings: ApiSettings,
    settings: Settings,
) -> None:
    conn = sqlite3.connect(api_settings.db_path)
    row = registry.get_document(conn, tenant_id=tenant_id, document_id=document_id)
    if row is None:
        logger.error("ingest job for missing row %s", document_id); return

    cfg = clone_for_ingest(base_config, row)

    def on_event(ev: IngestEvent) -> None:
        if ev.type == "stage_started":
            registry.update_status(conn, document_id=document_id, status=_to_api(ev.stage))
        elif ev.type == "progress_tick":
            registry.update_progress(conn, document_id=document_id,
                                     pct=ev.completed * 100 // max(ev.total, 1))

    try:
        result = run_ingest_pipeline(IngestRequest(
            config=cfg,
            output_dir=api_settings.run_dir(document_id),
            settings=settings,
            on_event=on_event,
            strict=False,
        ))
    except Exception as exc:                       # pipeline raised
        registry.update_status(conn, document_id=document_id,
                               status="failed", error=str(exc))
        return

    if result.errors:                              # per-source failures, strict=False
        registry.update_status(
            conn, document_id=document_id, status="failed",
            error="; ".join(f"{e.stage}:{e.error}" for e in result.errors),
        )
        return

    registry.update_status(
        conn, document_id=document_id, status="ready",
        chunk_count=result.indexing.chunk_count if result.indexing else 0,
        run_id=result.run_id,
        collection=result.collection_name,
    )
```

### 6.1 Event → status mapping

Mirrors the master plan's table, restated for completeness:

| `IngestEvent`               | Status set    | Other columns set |
|-----------------------------|---------------|-------------------|
| `stage_started(parser)`     | `parsing`     | `progress_pct=10` |
| `stage_started(preprocess)` | (no change)   | `progress_pct=25` |
| `stage_started(chunk)`      | `chunking`    | `progress_pct=50` |
| `stage_started(index)`      | `indexing`    | `progress_pct=70` |
| `progress_tick(...)`        | (no change)   | `progress_pct = 70 + completed * 30 / total` |
| `stage_completed(index)`    | (set on return) | — |
| `source_failed(...)`        | `failed`      | `error` populated |
| Exception escapes           | `failed`      | `error` populated |

`updated_at` is bumped on every transition.

### 6.2 Why intermediate states matter

The intermediate `parsing → chunking → indexing` states are nearly
free (one extra row update per stage) and dramatically improve the
polling UX — a UI can show "Indexing 142 chunks…" instead of a generic
"pending". They also map 1:1 to events the pipeline already emits, so
we are not inventing state we cannot report. This was the kickoff
decision; we keep it.

### 6.3 Crash recovery

Phase 1 has no recovery path: `BackgroundTasks` runs in-process. A
uvicorn restart while a doc is `parsing` strands it. Phase 2's queue
+ reconciliation job (master plan items P2-1 and P2-14) closes this
hole; Phase 1 documents it as a known limitation and the ops manual
calls out "after a restart, query for `parsing/chunking/indexing` rows
older than X minutes and decide manually".

---

## 7. Phase 2 cutover

```
┌───────────────── kubernetes / fargate / nomad ─────────────────┐
│                                                                │
│   client                                                       │
│      │  Authorization: Bearer rk_live_...                      │
│      ▼                                                         │
│  ┌────────── ingress (nginx / cloud lb) ──────────┐            │
│  │                                                │            │
│  │      ┌───── api pods (N) ─────┐                │            │
│  │      │ uvicorn + FastAPI      │                │            │
│  │      │ no BackgroundTasks     │                │            │
│  │      │ enqueue → arq/redis    │──────┐         │            │
│  │      └────────────────────────┘      │         │            │
│  │                                      ▼         │            │
│  │                                ┌──────────┐    │            │
│  │                                │  redis   │    │            │
│  │                                │  arq queue│   │            │
│  │                                └─────┬────┘    │            │
│  │                                      │         │            │
│  │      ┌──── worker pods (M) ──┐       │         │            │
│  │      │ arq worker            │◀──────┘         │            │
│  │      │ run_ingest_pipeline   │                 │            │
│  │      └──────────┬────────────┘                 │            │
│  │                 │                              │            │
│  │      ┌──────────┴──────────┐                   │            │
│  │      ▼                     ▼                   │            │
│  │  ┌──────────┐         ┌──────────┐             │            │
│  │  │ Postgres │         │  S3/GCS  │             │            │
│  │  │ registry │         │ uploads  │             │            │
│  │  └──────────┘         └──────────┘             │            │
│  └────────────────────────────────────────────────┘            │
│                                                                │
│         shared services: Qdrant, OpenAI, Cohere                │
└────────────────────────────────────────────────────────────────┘
```

What changes from Phase 1:

| Concern | Phase 1 | Phase 2 |
|---|---|---|
| Process count | 1 | API pods + worker pods, scaled independently |
| Job queue | `fastapi.BackgroundTasks` | Arq + Redis (master plan P2-1) |
| Registry | SQLite WAL on local disk | Postgres (P2-2) |
| Uploads | Local disk under `data/api/uploads/` | Object storage via `src/core/artifact_store/s3.py` (P2-3) |
| Auth | `X-Tenant-ID` header (trusted) | `Authorization: Bearer` → `tenants` table (P2-4) |
| Idempotency | None | `Idempotency-Key` cache + content-hash dedup (P2-5) |
| Rate limiting | None | `slowapi` on Redis (P2-6) |
| Observability | stdout logs | structured logs + Prometheus + OTEL (P2-7) |
| Health probes | None | `/healthz` + `/readyz` (P2-8) |

Module changes are local: `src/api/services/ingest.py` swaps
`BackgroundTasks` for an Arq enqueue; `src/api/registry.py` swaps the
`sqlite3` driver for `asyncpg`; `src/api/storage.py` switches the
`stage_upload` implementation to write to S3 via the existing
`artifact_store` interface. Routes and DTOs do **not** change. A
single feature flag (`RAG_API_PHASE`, default `1`) in `ApiSettings`
gates the runtime selection so both code paths can coexist during
the cutover.

---

## 8. Security model

### 8.1 Phase 1 (internal-only)

- Trust boundary: VPN. `X-Tenant-ID` is unauthenticated; treat it as a
  tag, not a credential.
- File uploads are streamed to disk under
  `data/api/uploads/{tenant_id}/{document_id}/{orig_name}`. We sanitize
  `orig_name` (strip path separators, `..`, NUL) before writing.
- Validators reject MIME types we cannot parse so an attacker cannot
  drop `.exe`s in the uploads dir.
- The pipeline calls into LLM/embedding providers — **only** with text
  pulled from the document and never with caller-controlled
  parameters. The endpoint surface does not let a request choose
  embedding model, generation model, or system prompt (Phase 1 of the
  master plan deliberately keeps system_prompt out).

### 8.2 Phase 2 (external)

- API keys are randomly generated 32-byte tokens, hashed at rest with
  `argon2id`; one-time display when issued. Stored in a `tenants`
  table — see [`database.md` § 2](database.md#2-table-tenants-phase-2).
- `tenant_id` is **derived** from the bearer key. The wire field
  `X-Tenant-ID` is **rejected** if present; clients that linger on the
  Phase-1 header get a 400 with `unauthenticated`.
- `tenant_id` regex `^[a-z0-9_-]{1,64}$` enforced in middleware.
  Upload directory uses a `sha256(tenant_id)[:16]` prefix so user
  input never lands on disk verbatim — defence in depth against path
  traversal even if validation slips. Master plan P2-15.
- All documents-related SQL is parameterised; the filter translator
  emits parameter placeholders, never string-concatenated values.
- `/v1/openapi.json` and `/v1/docs` are gated behind auth in any
  deploy profile other than `local`.

---

## 9. Observability

### 9.1 Phase 1

- stdout JSON via Python `logging` (no `structlog` yet — keep deps
  thin). Each log record carries `request_id`, `tenant_id`,
  `document_id` where applicable.
- The pipeline's existing tracer (`src/core/tracing/`) continues to
  emit LangSmith spans for retrieve/rerank/generate. We extend it
  with a single FastAPI middleware that injects `request_id` into the
  context so spans link to log records.

### 9.2 Phase 2

- Prometheus metrics on `/metrics` (gated). Minimum set:
  - `http_requests_total{route, status_code}` (counter)
  - `http_request_duration_seconds{route}` (histogram, p50/p95/p99)
  - `ingest_stage_duration_seconds{stage, status}` (histogram)
  - `ingest_queue_depth` (gauge, scraped from Arq)
  - `retrieval_chunks_returned` (histogram)
- OpenTelemetry HTTP server instrumentation; pipeline tracer gets a
  thin compatibility shim so spans nest under the HTTP request span.
- Logs ship to whatever the deploy environment provides (CloudWatch,
  Loki, etc.); the API does not bundle a sink.

---

## 10. Capacity assumptions

Numbers are budgets, not promises. Adjust after the first load test
(master plan polish item).

| Dimension | Phase 1 budget | Phase 2 target |
|---|---|---|
| Concurrent uploads | 4 | 100 (worker fleet) |
| Concurrent retrievals | 16 | 1000 |
| Sustained ingest throughput | 1 doc / 90 s (avg PDF) | 60 docs / min / worker pod |
| Retrieval p95 (no rerank) | 250 ms | 250 ms |
| Retrieval p95 (with rerank) | 1.5 s | 1.5 s |
| Generation p95 | n/a | 6 s for ≤ 1k-token completions |
| Upload size | ≤ 100 MB | ≤ 500 MB (S3 multipart) |

The retrieval p95 numbers come straight from the BENCHMARK.md row
findings on PJ-doc — the reranker correctly defaults off at the
retrieval layer; the API does not change that.

---

## 11. Testing strategy

| Test type | Tooling | Phase 1 coverage |
|---|---|---|
| Unit | pytest + `httpx.AsyncClient` against `app` directly | Routes, registry, storage, filter translator, error envelope |
| Pipeline integration | pytest + in-memory Qdrant (`path=":memory:"`) | Upload → status `ready` → chunks queryable; corrupt PDF → status `failed` |
| Contract | Generated OpenAPI snapshot, asserted in `tests/unit/api/test_openapi_shapes.py` | DTO shape parity with `apis_design.md` |
| Load | `k6` profile (Phase 2 polish) | — |

Unit tests use ephemeral SQLite (`tmp_path / "registry.db"`) and
ephemeral Qdrant (`:memory:`); no shared state between tests.
