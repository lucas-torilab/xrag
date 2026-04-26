# API Design — HTTP Surface for `rag-ir-v2`

> **Companion docs.** System architecture in [`system.md`](system.md);
> persistence in [`database.md`](database.md). Phase split, blockers,
> and rationale in
> [`docs/sub-plans/api-endpoints-plan.md`](../../docs/sub-plans/api-endpoints-plan.md)
> — this file is the public-facing contract.
>
> **Reference shape.** Endpoint paths, naming, filter operators, and
> status enum borrow from the [Ragie API](https://docs.ragie.ai/reference/)
> so callers familiar with Ragie can adopt this service with minimal
> friction. We deliberately diverge where Ragie's choices do not fit
> our pipeline — those divergences are called out inline.

---

## 1. Goals

A single HTTP service that exposes ingestion and retrieval (and,
post-Phase-1, generation) over four surfaces:

| Surface | Phase | Notes |
|---|---|---|
| `POST   /v1/documents`              | 1 | Upload + async ingest. |
| `GET    /v1/documents`              | 2 | List with cursor + filter. |
| `GET    /v1/documents/{id}`         | 1 | Read status + metadata. |
| `GET    /v1/documents/{id}/chunks`  | 1 | Paginate indexed chunks. |
| `DELETE /v1/documents/{id}`         | 2 | Remove row + chunks + file. |
| `PATCH  /v1/documents/{id}/metadata`| 2 | Update doc-level metadata. |
| `POST   /v1/documents/{id}:retry`   | 2 | Re-queue a `failed` doc. |
| `POST   /v1/retrievals`             | 1 | Pure retrieval. |
| `POST   /v1/generations`            | 2 | Retrieval-augmented generation. |
| `GET    /v1/partitions`             | 2 | List logical partitions (= tenants). |
| `POST   /v1/instructions`           | 3 | Persistent system prompts (Ragie parity). |
| `GET    /healthz`, `/readyz`        | 2 | Liveness + readiness probes. |

**Non-goals (any phase):**

- Bulk upload (`POST /v1/documents:batch`). Out of scope; future work.
- Webhooks, SSE, WebSocket. Polling only in v1; SSE under
  `/v1/documents/{id}/events` slated for Phase 3.
- File replacement at the same `id`. Delete-then-create instead.
- Re-exposing every YAML knob. The operator picks the base
  `AppConfig`; the API does not let the caller swap parser, chunker,
  embedding, or retriever. See [`system.md` § 4](system.md#4-config-resolution).

---

## 2. Common conventions

### 2.1 Base URL & versioning

```
{scheme}://{host}/v1
```

All endpoints sit under `/v1`. The version is mandatory from day one
even though Phase 1 ships as `/v1` only — it is cheap insurance against
breaking-change handcuffs later. Bumping to `/v2` is reserved for
backwards-incompatible changes; additive changes never bump.

### 2.2 Content type & encoding

| | Request | Response |
|---|---|---|
| Default | `application/json; charset=utf-8` | `application/json; charset=utf-8` |
| Upload | `multipart/form-data`             | (still JSON) |

UTF-8 only. Field names are **snake_case**. Timestamps are **ISO 8601
UTC** with millisecond precision and a trailing `Z`
(`2026-04-26T08:14:32.512Z`).

### 2.3 Identifiers

| Resource | Format |
|---|---|
| Document | `doc_` + 26-char Crockford-base32 ULID — `doc_01HXY3J7B0Q2T1V0WC9V8M2K8R` |
| Chunk | `{doc_id}:chunk:{n}` — preserves the chunker's existing scheme (see `src/core/chunker/section_table.py:62-68`) |
| Run | The pipeline's existing `run_id` (UTC stamp + 4-char hex) is surfaced unchanged on the document row |
| Tenant / partition | `^[a-z0-9_-]{1,64}$`, lowercase ASCII |

Picked ULID over UUID4 to keep document IDs sortable by creation time
— it makes pagination tail behavior deterministic and is what most
modern Ragie-style APIs ship today. Caller-supplied `external_id` is
stored verbatim; we never derive routing from it.

### 2.4 Headers

| Header | Direction | Phase | Notes |
|---|---|---|---|
| `Authorization: Bearer <key>` | request | 2+ | Per-tenant API key. Issued via the `rag-api create-tenant` admin CLI. The key resolves the tenant; clients do not pass `X-Tenant-ID` once auth is on. |
| `X-Tenant-ID` | request | 1 only | Phase 1 only. Trusted, unauthenticated. Defaults to `default`. **Removed** the moment Phase 2 auth lands. |
| `partition`   | request | 2+ | Optional. Same name Ragie uses; in our model it shadows the tenant for retrieval scoping. See [§ 8](#8-partitions-and-tenants). |
| `Idempotency-Key` | request | 2+ | Stripe-style. Caller-supplied UUID; results cached for 24 h. |
| `X-Request-ID` | request → response | 1 | If supplied, echoed; otherwise generated. Threaded through logs and traces. |
| `Retry-After` | response | 2+ | Seconds. Returned on 429 / 503. |

### 2.5 Pagination

Cursor-based. No offset/limit — Ragie's pattern, and it survives
inserts during pagination, which offsets do not.

```http
GET /v1/documents?page_size=50&cursor=eyJvIjoiYWJjMTIzIn0%3D
```

```json
{
  "items": [ ... ],
  "pagination": {
    "next_cursor": "eyJvIjoiYWJjMTIzIn0=",
    "has_more": true
  }
}
```

`next_cursor` is opaque base64-encoded JSON. Clients echo it back
verbatim; the server treats it as a black-box continuation token. When
no more pages remain `next_cursor` is `null` and `has_more` is `false`.
`page_size` is bounded `1 ≤ n ≤ 100`, default 10 — same as Ragie's
`/documents` so callers can switch without retuning page sizes.

### 2.6 Filter expressions

Used by `GET /v1/documents`, `POST /v1/retrievals`, and (Phase 3)
`POST /v1/generations`. The filter object speaks the **MongoDB-style
operator subset Ragie has standardised on** so callers can copy
existing Ragie queries unchanged.

```json
{
  "filter": {
    "$and": [
      { "status": { "$eq": "ready" } },
      { "metadata.doc_type": { "$in": ["10-K", "10-Q"] } },
      { "created_at": { "$gte": "2026-01-01T00:00:00Z" } }
    ]
  }
}
```

| Operator | Applies to | Notes |
|---|---|---|
| `$eq`, `$ne` | scalar | Equality / non-equality. |
| `$gt`, `$gte`, `$lt`, `$lte` | string, number, ISO date | String compare is lexicographic. |
| `$in`, `$nin` | scalar | RHS is array. |
| `$and`, `$or` | array of clauses | Non-trivially combinable. |

Implementation translates the tree into the existing Qdrant payload
filter (`src/core/vector_store/qdrant.py:242-269`). A leaf with
`$eq`/scalar maps to Qdrant `MatchValue`; `$in` maps to `MatchAny`. We
expand the translator for `$ne`, `$gt`/`$gte`/`$lt`/`$lte`, `$nin`,
and boolean composition — all are already supported by Qdrant via
`must` / `must_not` / `should` and `Range`. See
[`system.md` § 5.3](system.md#53-filter-translation) for the mapping
table.

### 2.7 Errors

Single, uniform body:

```json
{
  "error": {
    "code": "document_not_found",
    "message": "No document with id doc_01HXY... in partition default.",
    "request_id": "req_01HXZ...",
    "details": null
  }
}
```

| HTTP | `code` | When |
|---|---|---|
| 400 | `invalid_request` | Body fails Pydantic validation; out-of-range params; malformed cursor. |
| 401 | `unauthenticated` | Missing / bad bearer (Phase 2). |
| 402 | `quota_exceeded` | Reserved (Ragie parity). |
| 403 | `forbidden` | Auth ok but tenant cannot access resource. |
| 404 | `document_not_found` / `partition_not_found` | Resource missing for caller's tenant. |
| 409 | `document_not_ready` / `document_already_exists` | State mismatch. |
| 413 | `payload_too_large` | Upload > `max_upload_mb`. |
| 415 | `unsupported_media_type` | MIME or file extension rejected. |
| 422 | `validation_error` | Semantically valid but unprocessable (e.g. metadata schema violation). |
| 429 | `rate_limited` | Token bucket exhausted; `Retry-After` set. |
| 500 | `internal_error` | Unhandled exception. Log; do not echo trace. |
| 503 | `retrieval_not_configured` | Operator config is missing `embedding`/`vector_store`/`retrieval`. |

`code` is stable across versions — clients may match on it. `message`
may change. `details` is endpoint-specific and free-form (e.g. a list
of Pydantic field errors).

### 2.8 Status code conventions

- `200 OK` — successful read.
- `201 Created` — synchronous create returning the full row.
- `202 Accepted` — async create; the row exists but processing is in
  flight (used by `POST /v1/documents`).
- `204 No Content` — delete or PATCH-with-no-body-back.

---

## 3. Documents

### 3.1 `POST /v1/documents`

Upload one file and start async ingestion. Mirrors Ragie's
[`createDocument`](https://docs.ragie.ai/reference/createdocument), but
restricts the supported MIME set to what our parser pipeline handles
today, and **omits** Ragie's `mode` / `workflow` fields — they are
fixed by the operator's `AppConfig`.

**Request — `multipart/form-data`:**

| Field | Type | Required | Notes |
|---|---|---|---|
| `file` | binary | yes | PDF or DOCX. ≤ `ApiSettings.max_upload_mb` (default 100MB). |
| `name` | string | no | Display name; defaults to original filename. ≤ 255 chars. |
| `external_id` | string | no | Caller's stable id. Indexed `(tenant_id, external_id)`. ≤ 255 chars, stored verbatim. |
| `metadata` | string (JSON) | no | Flat dict, ≤ 16 keys. Values: `string`, `number`, `bool`, `string[]` (≤ 32 entries). Stored on the row; **not** propagated to chunk payloads in Phase 1 (see § 7). |
| `partition` | string | no | Phase 2+. Defaults to the tenant's default partition. |

**Phase 1 only:** `X-Tenant-ID` header (default `default`).

**Validation:**

- `Content-Type` of the file part must be `application/pdf` or
  `application/vnd.openxmlformats-officedocument.wordprocessingml.document`.
  As a fallback we accept the suffixes `.pdf` / `.docx` even when the
  client's MIME is generic. Phase 2 adds libmagic sniffing
  (P2-9 in the master plan) — never trust the client's content_type
  in production.
- Size ≤ `max_upload_mb`, streamed to disk; we never load the file
  fully in memory.
- `metadata` parses as JSON, enforces the shape above.

**Response — `202 Accepted`:**

```json
{
  "id": "doc_01HXY3J7B0Q2T1V0WC9V8M2K8R",
  "external_id": "internal-2026-01",
  "tenant_id": "default",
  "partition": "default",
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

**Side effects:**

1. File staged at `data/api/uploads/{tenant_id}/{document_id}/{orig_name}`
   (Phase 2: object storage key under `tenants/{hash16}/documents/{id}/`).
2. Row inserted into `documents` with `status='pending'`.
3. Background ingest job enqueued.

**Errors:** `400 invalid_request`, `413 payload_too_large`,
`415 unsupported_media_type`, `422 validation_error`, `429`, `500`.

**Idempotency (Phase 2):** clients pass `Idempotency-Key`; replays
within 24 h return the original 202 response with no second ingest.
We additionally store `sha256(file)` on the row; the second upload of
the same content + tenant returns `409 document_already_exists` unless
`?force=true` is set.

### 3.2 `GET /v1/documents`

List documents for the caller's tenant, newest first.

**Query params:**

| Name | Type | Default | Notes |
|---|---|---|---|
| `cursor` | string | — | Opaque pagination cursor. |
| `page_size` | int | 10 | 1–100. |
| `filter` | string (JSON) | — | Filter expression over registry columns: `status`, `created_at`, `updated_at`, `external_id`, `metadata.*`, `name`. |

**Response — `200 OK`:**

```json
{
  "items": [ /* DocumentResponse[] */ ],
  "pagination": { "next_cursor": "...", "has_more": true }
}
```

The `items` element shape is identical to § 3.1. Sort is
`(created_at DESC, id DESC)` — deterministic when two docs share a
millisecond.

**Phase:** 2. Phase 1 callers list by storing IDs themselves.

### 3.3 `GET /v1/documents/{document_id}`

Read one document. Same body shape as § 3.1.

**Status enum:**

| Status | Meaning |
|---|---|
| `pending` | Row created, background job queued, not yet running. |
| `parsing` | Parser stage in progress. |
| `chunking` | Chunk stage in progress (preprocess is folded under `parsing` to keep the surface compact). |
| `indexing` | Embedding + vector-store stage in progress. |
| `ready` | All stages complete; chunks queryable. |
| `failed` | A stage raised; `error` populated. |

The transitions `pending → parsing → chunking → indexing → ready` are
driven by `IngestEvent.stage_started` callbacks (see
[`system.md` § 6](system.md#6-ingest-job-lifecycle)). `progress_pct`
is best-effort: `0` until parsing starts, `25` per completed stage,
nudged to a per-batch fraction during indexing thanks to the
`ProgressTick` events the pipeline already emits
(`src/models/ingest.py:68-77`).

> **Why a coarser status enum than Ragie.** Ragie exposes
> `pending → partitioning → partitioned → refined → chunked → indexed
> → summary_indexed → keyword_indexed → ready`. Useful but tied to
> their pipeline. Ours emits four `stage_*` events; we expose those
> verbatim and resist inventing intermediate states the pipeline can
> not actually report.

**Errors:** `404 document_not_found`.

### 3.4 `GET /v1/documents/{document_id}/chunks`

Paginate chunks indexed for one document. Sorted by `chunk_index ASC`,
matching Ragie's
[`getDocumentChunks`](https://docs.ragie.ai/reference/getdocumentchunks).

**Query params:**

| Name | Type | Default | Notes |
|---|---|---|---|
| `cursor` | string | — | Opaque continuation token. |
| `page_size` | int | 10 | 1–100. |
| `start_index` | int | — | Inclusive lower bound on `chunk_index`. |
| `end_index` | int | — | Inclusive upper bound. |

**Response — `200 OK`:**

```json
{
  "document_id": "doc_01HXY...",
  "chunks": [
    {
      "id": "doc_01HXY:chunk:42",
      "document_id": "doc_01HXY...",
      "index": 42,
      "text": "Free cash flow for 2023 was $4.2 billion ...",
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

**Field source.** `id`, `document_id`, `index`, `text`, and the
metadata block are projected from the chunk record produced by
`SectionTableChunker.run()` (see
`src/core/chunker/section_table.py:62-91`). Renames are kept narrow:
`chunk_id → id`, `doc_id → document_id`, `chunk_index → index`,
`content → text`. Everything else lives under `metadata` so the
external surface does not leak internal field names like
`content_with_weight`, `important_kwd`, `question_kwd`, `summary_kwd`.

**Behavior:**

- `404 document_not_found` if the row is missing.
- `409 document_not_ready` while `status != "ready"`.
- Implementation calls `BaseVectorStore.scroll(filter=..., limit=...,
  cursor=...)` — a new method introduced as part of this work
  (see [`system.md` § 5.5](system.md#55-vectorstore-scroll-extension);
  refactor item 3 in the master plan). Filter is
  `tenant_id == X AND doc_id == document_id`.

### 3.5 `DELETE /v1/documents/{document_id}` (Phase 2)

Remove the document row, delete the staged file, and scrub all chunks
for that `doc_id` from the vector store. No-op for a missing id
(idempotent delete) — return 204 either way.

**Response — `204 No Content`.**

**Implementation:** depends on adding `delete_by_filter` to the
vector-store interface (already on the master ingest plan's
future-work list). Until that lands, we return `501 not_implemented`.

### 3.6 `PATCH /v1/documents/{document_id}/metadata` (Phase 2)

Replace the doc-level `metadata` blob. Does not re-trigger ingest.

**Request:**

```json
{ "metadata": { "doc_type": "10-K", "year": 2024 } }
```

**Response — `200 OK` with the updated `DocumentResponse`.**

### 3.7 `POST /v1/documents/{document_id}:retry` (Phase 2)

Re-queue a `failed` document. Cheap once the queue from
master plan P2-1 exists. Increments `retry_count`; rejects after 3.

**Response — `202 Accepted` with the `DocumentResponse`.**

**Errors:** `409 document_not_failed`, `409 retry_limit_exceeded`.

---

## 4. Retrievals

### 4.1 `POST /v1/retrievals`

Run pure retrieval against the indexed corpus.

**Request:**

```json
{
  "query": "what was free cash flow in 2023?",
  "top_k": 8,
  "rerank": true,
  "max_chunks_per_document": 2,
  "filter": {
    "$and": [
      { "metadata.doc_type": { "$eq": "10-K" } },
      { "document_id": { "$in": ["doc_01HXY...", "doc_01HXZ..."] } }
    ]
  }
}
```

| Field | Type | Default | Notes |
|---|---|---|---|
| `query` | string | required | 1 ≤ len ≤ 4000. |
| `top_k` | int | from base config (`retrieval.options.top_k` or 8 — Ragie's default) | 1–50. |
| `rerank` | bool | from base config (`retrieval.reranker.enable`) | Per-request override. |
| `max_chunks_per_document` | int | — | Beta. After fusion + rerank, trim to ≤ N chunks per `document_id`. Ragie parity. |
| `filter` | object | — | See § 2.6. `document_id` is special-cased onto Qdrant's payload filter; everything else goes through the generic translator. |
| `partition` | string | — | Phase 2. See § 8. |

`recency_bias` (Ragie) is **deferred** — we do not currently store an
ingest timestamp on chunk payloads. Tracked in [§ 11](#11-future-work).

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
  "request_id": "req_01HXZ..."
}
```

**Behavior:**

- Tenant filter is **always** added — identical to
  `_apply_pipeline_filter` (`src/pipelines/rag_query.py:21-35`),
  which we lift into `src/pipelines/helpers.py` as a reusable helper
  (refactor item 1 in the master plan).
- The reranker, embedding, vector store, and retriever are built once
  per process at lifespan startup and reused per request — see
  [`system.md` § 5.4](system.md#54-retrieval-service-singleton).
- Pure retrieval. **No** generation — generation is § 5.

**Errors:** `400 invalid_request`, `422 validation_error`,
`429 rate_limited`, `503 retrieval_not_configured`.

### 4.2 Score semantics

`score` is whatever the active retriever produced as its primary
ranking signal:

| Retriever | Scale | Meaning |
|---|---|---|
| `simple` (vector-only) | 0..1 (cosine) | Higher is more similar. |
| `hybrid` (BM25 + vector RRF) | 0..1-ish | RRF-fused rank score (`src/core/retrieval/hybrid.py:44-58`). Higher is better. **Not** a probability. |
| `hybrid` + reranker | reranker output | Cohere rerank score; higher is better. |

The score scale is **not** comparable across retrievers — this is the
same caveat Ragie surfaces. Clients should treat it as a relative
ordering, not an absolute relevance.

### 4.3 Family deduplication

If the operator's base config sets `retrieval.options.dedup_family =
true` (default in `rag-ir-mvp3.yml`), we drop parent/child near-
duplicates from the candidate set before reranking. This is invisible
on the wire — no API surface — but it changes the result count: the
retriever may be asked for more candidates internally to compensate
(`DEDUP_OVERFETCH = 2` in `src/pipelines/helpers.py:18`). Documented
here so callers don't see a surprise mismatch between requested
`top_k` and the count returned (which can be smaller, but never
larger).

---

## 5. Generations (Phase 2)

### 5.1 `POST /v1/generations`

Retrieval-augmented generation: retrieve, then run the LLM on the
fused context. Wraps `run_rag_query` (`src/pipelines/rag_query.py`).

**Request:**

```json
{
  "query": "Summarise free cash flow trends 2021–2024.",
  "messages": [
    { "role": "user", "content": "Summarise free cash flow trends 2021–2024." }
  ],
  "top_k": 8,
  "rerank": true,
  "filter": { "metadata.doc_type": { "$eq": "10-K" } },
  "system_prompt": "Answer concisely with citations.",
  "stream": false
}
```

| Field | Type | Default | Notes |
|---|---|---|---|
| `query` | string | required if `messages` absent | Single-turn shortcut. |
| `messages` | array | required if `query` absent | Multi-turn. Last `user` message is the retrieval query. |
| `top_k`, `rerank`, `filter`, `partition` | — | — | Same as § 4. |
| `system_prompt` | string | from base config | Overrides the configured prompt. |
| `stream` | bool | `false` | When `true`, response switches to text/event-stream. |

**Response — `200 OK` (non-streaming):**

```json
{
  "answer": "Free cash flow grew from ...",
  "model": "gpt-4.1-nano",
  "context_chunk_ids": ["doc_01HXY:chunk:42", "doc_01HXY:chunk:43"],
  "scored_chunks": [ /* same as § 4.1 */ ],
  "usage": {
    "prompt_tokens": 4123,
    "completion_tokens": 187,
    "total_tokens": 4310
  },
  "request_id": "req_01HXZ..."
}
```

**Streaming:** `Accept: text/event-stream` (or `stream=true`). Events:

| Event | Payload |
|---|---|
| `retrieval` | `{ "scored_chunks": [...] }` — once, before generation. |
| `delta` | `{ "text": "...partial..." }` — many. |
| `done` | `{ "answer": "...", "usage": {...} }` — once. |
| `error` | `{ "code": "...", "message": "..." }` — terminal. |

### 5.2 `POST /v1/retrievals` vs `POST /v1/generations`

Two endpoints, not one with a `generate=true` flag. Reasons:

1. They have different SLAs — retrieval is sub-second, generation is
   seconds-to-minutes.
2. Different rate-limit buckets: a UI may legitimately fire 100
   retrievals/min and 10 generations/min.
3. Pricing observability is cleaner — generation requests cost LLM
   spend; retrievals don't.

---

## 6. Partitions (Phase 2)

Ragie's "partition" concept maps onto our "tenant_id" field. We expose
the term `partition` on the wire — Ragie callers expect it — while
keeping `tenant_id` as the internal column. Most users will set
`partition == tenant_id`; only multi-tenant SaaS frontends will need
finer slicing.

| Method | Path | Purpose |
|---|---|---|
| `GET`  | `/v1/partitions` | List partitions visible to the caller. |
| `POST` | `/v1/partitions` | Create a partition. Body: `{ "id": "<slug>" }`. |
| `DELETE` | `/v1/partitions/{id}` | Delete (refuses if any documents reference it). |

Partition records live in a small `partitions` table — see
[`database.md` § 3](database.md#3-table-partitions-phase-2). For
Phase 1 there is exactly one implicit partition per tenant called
`default`; the API silently coerces missing-or-empty `partition` to
that name.

---

## 7. Metadata propagation

Phase 1 stores caller-supplied `metadata` only on the `documents` row.
It is **not** copied into chunk payloads, so it is **not** filterable
on `POST /v1/retrievals`. This matches the explicit "future work" item
in the master plan and keeps Phase 1 free of changes to
`SourceConfig` and the chunker.

Phase 2 wires `metadata` through `IngestRequest` so the indexing stage
stamps each chunk's payload with `metadata.<key>` namespaced fields.
Once that lands, retrieval filter expressions like
`metadata.doc_type == "10-K"` resolve at the vector store, not at the
registry.

---

## 8. Partitions and tenants

| Term | Phase 1 | Phase 2 |
|---|---|---|
| **tenant** | The thing `X-Tenant-ID` selects (no auth). | The thing the bearer key resolves to (one tenant per key). |
| **partition** | Implicit `default`. | Named slice **inside a tenant**. Optional. |

Filters always combine: `(tenant_id = caller_tenant) AND
(partition = req.partition OR req.partition IS NULL)`. A request that
crosses tenants is rejected at the auth layer; a request inside a
tenant that omits `partition` returns documents from every partition
that tenant owns — Ragie's behaviour.

---

## 9. End-to-end examples

### 9.1 Upload + poll + retrieve (Phase 1)

```bash
# 1. Upload.
curl -sX POST http://localhost:8000/v1/documents \
  -H 'X-Tenant-ID: acme' \
  -F file=@10-K-2024.pdf \
  -F 'metadata={"doc_type":"10-K","year":2024}'
# {"id":"doc_01HXY...","status":"pending",...}

# 2. Poll.
DOC=doc_01HXY3J7B0Q2T1V0WC9V8M2K8R
until curl -s http://localhost:8000/v1/documents/$DOC \
        -H "X-Tenant-ID: acme" \
        | jq -e '.status == "ready" or .status == "failed"' > /dev/null; do
  sleep 5
done

# 3. Retrieve.
curl -sX POST http://localhost:8000/v1/retrievals \
  -H 'X-Tenant-ID: acme' -H 'Content-Type: application/json' \
  -d '{
        "query": "free cash flow 2023",
        "top_k": 8,
        "filter": { "document_id": { "$eq": "'$DOC'" } }
      }'
```

### 9.2 Cross-doc retrieval with metadata filter (Phase 2+)

```bash
curl -sX POST http://localhost:8000/v1/retrievals \
  -H 'Authorization: Bearer rk_live_...' \
  -H 'Content-Type: application/json' \
  -d '{
        "query": "stranded asset disclosures",
        "top_k": 12,
        "rerank": true,
        "max_chunks_per_document": 2,
        "filter": {
          "$and": [
            { "metadata.doc_type": { "$in": ["10-K", "20-F"] } },
            { "metadata.year": { "$gte": 2022 } }
          ]
        }
      }'
```

### 9.3 Streaming generation (Phase 2)

```bash
curl -N -X POST http://localhost:8000/v1/generations \
  -H 'Authorization: Bearer rk_live_...' \
  -H 'Accept: text/event-stream' \
  -H 'Content-Type: application/json' \
  -d '{
        "query": "Summarise FCF trends 2021–2024.",
        "top_k": 8,
        "stream": true
      }'
```

---

## 10. OpenAPI

The service publishes OpenAPI 3.1 at `/v1/openapi.json` and
Swagger UI at `/v1/docs`. Both are gated behind auth in any
non-development deploy (master plan polish item).

The spec is generated automatically by FastAPI from the Pydantic
models in `src/api/models.py`; we never hand-edit it. Schemas listed
in this document are the source of truth — tests assert
shape parity (`tests/unit/api/test_openapi_shapes.py`).

---

## 11. Future work

Tracked here so we do not lose them — each becomes its own work
item.

- **`recency_bias` parity.** Stamp ingest timestamp into chunk payload,
  re-rank by exponential decay during retrieval. Ragie field name; our
  flag name.
- **Chunk-level metadata filters.** Currently filter operators on
  `metadata.*` resolve only on `GET /v1/documents`; on `/v1/retrievals`
  they require § 7's chunk-payload propagation.
- **Bulk upload (`/v1/documents:batch`)**: zip / multipart-multi.
- **Webhook on `ready` / `failed`.**
- **SSE event stream `GET /v1/documents/{id}/events`.**
- **Connections / source connectors** — Ragie has Google Drive,
  Notion, etc. We will model these as `src/core/source_connector/`
  providers; out of scope for this plan.
- **Entity extraction endpoint** (Ragie parity, low priority).
- **Per-tenant model overrides** (different embedding models per
  tenant) — costs are concentrated in two places: changing the
  collection-per-tenant story, and gating retrieval against an
  `embedding_model` payload field that already exists
  (`src/pipelines/indexing.py:142-147`).
