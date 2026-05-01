# API Schema & Data Model — Deep Review

> Tech-lead deep dive on the wire schema and persistence layer behind
> [`apis_design.md`](apis_design.md), [`database.md`](database.md),
> and [`phase1.md`](phase1.md). Focus: real issues hiding in the
> details, not architecture.
>
> Companion to [`phase1_review.md`](phase1_review.md), which covers
> production-readiness gaps in the *implementation*. This file covers
> gaps in the *contract*.

---

## TL;DR

Three categories of issue:

1. **One real contract conflict** — `filter.document_id` (operator
   style) vs `filter.document_ids` (array shorthand). The two plan
   docs disagree. Pick one; pin it with a JSON-Schema test.
2. **Six things underspecified that will break implementation** —
   chunk-metadata projection schema, score-type signal, timestamp
   precision, error-envelope canonicalisation for Pydantic 422s,
   cursor versioning, multipart spool behaviour.
3. **Five things that should change in the data model now, before
   any code lands** — bound `error` text, split progress into stage
   + percent, JSON1 over TEXT-parse-in-Python, `tenant_id` regex in
   Phase 1, persisted ingest timing columns.

Pick a side on (1), spec (2), apply (3) — total budget ~2 h of
schema work. None of this is implementation; it's getting the
contract right *before* implementation.

---

## 1. The conflict: `document_id` vs `document_ids`

### 1.1 What the two docs actually say

`docs/sub-plans/api-endpoints-plan.md` (the master plan, kickoff):

```json
"filter": { "document_ids": ["doc_01HXY...", "doc_01HXZ..."] }
```

— a flat shorthand: a single key `document_ids`, value is an array.

`sub_plans/api/apis_design.md` (this design):

```json
"filter": {
  "$and": [
    { "metadata.doc_type": { "$eq": "10-K" } },
    { "document_id": { "$in": ["doc_01HXY...", "doc_01HXZ..."] } }
  ]
}
```

— Mongo-style: field key `document_id` (singular), operator `$in`.

These produce different OpenAPI schemas, different client SDKs,
different Pydantic models. **The mismatch will be caught the day
someone writes the validator and finds the request examples don't
parse.**

### 1.2 Recommendation: pick the Mongo-style. Here's why.

| Axis | shorthand `document_ids: [...]` | Mongo `document_id: {"$in": [...]}` |
|---|---|---|
| **Ragie parity** | No — Ragie uses Mongo operators | **Yes** |
| **Single-id case** | Caller writes `["doc_x"]` (still array) | Caller writes `{"$eq": "doc_x"}` — clean |
| **Composability** | Cannot combine with metadata filters or `$and`/`$or` | First-class composition |
| **Phase-2 path** | We end up shipping *both* (legacy + new). Painful. | Already future-proof |
| **Phase-1 simplicity** | Slightly less code | One regex in the parser whitelist |

The shorthand wins on Phase-1 simplicity *only*. It loses on
Ragie parity (the whole reason for our endpoint shape), on
composability, and on migration cost. Operator style wins.

### 1.3 Phase-1 implementation of the operator subset

Phase 1 supports exactly this on `/v1/retrievals`:

```jsonc
// Allowed:
{ "document_id": "doc_x" }                         // bare scalar = $eq sugar
{ "document_id": { "$eq": "doc_x" } }              // explicit $eq
{ "document_id": { "$in": ["doc_x", "doc_y"] } }   // $in over array

// Rejected with 400 invalid_request:
{ "document_id": { "$ne": "doc_x" } }              // not in Phase-1 subset
{ "metadata.foo": { "$eq": "bar" } }               // metadata filters Phase-2
{ "$and": [ ... ] }                                // composition Phase-2
```

The parser is ~30 lines. Bare-scalar shorthand is mostly a
copy-paste-from-tutorial concession; reject everything else loudly.

### 1.4 Naming: keep singular `document_id`

Pluralising to `document_ids` for the array case is the SQL-ism.
Mongo style names the *field*, not the *cardinality* — the operator
carries the cardinality (`$eq` = scalar, `$in` = array). Singular
matches the registry column (`documents.id`) and the Qdrant payload
key (`doc_id`). Pin it.

---

## 2. Underspecified shapes

### 2.1 Chunk metadata projection — what's in `metadata`?

`apis_design.md` § 3.4 shows an example chunk:

```json
{
  "id": "doc_01HXY:chunk:42",
  "document_id": "doc_01HXY...",
  "index": 42,
  "text": "Free cash flow ...",
  "metadata": {
    "chunk_strategy": "section_table",
    "chunk_type": "text",
    "page_number": 87,
    "heading_path": ["Liquidity and Capital Resources"],
    "parent_chunk_id": "doc_01HXY:chunk:39",
    "child_chunk_ids": []
  }
}
```

But the chunker actually emits more fields — see
`xrag/core/chunker/section_table.py:62-91` and the enrichment pass
that adds `important_kwd`, `question_kwd`, `summary_kwd`,
`content_with_weight` (`xrag/core/enrichment/`), plus
`embedding_model` and `tenant_id` from
`xrag/pipelines/indexing.py:142-147`.

**The unspecified question:** which of those flow through to the
public `metadata` block?

| Field | Currently in payload | Public? | Why |
|---|---|---|---|
| `chunk_strategy` | yes | **yes** | Caller may want to A/B retrievers' chunkers |
| `chunk_type` | yes (`text`/`table`/`section`) | **yes** | Useful filter target |
| `page_number` | yes | **yes** | Citations |
| `heading_path` | yes | **yes** | Citations + UX |
| `parent_chunk_id` | yes | **yes** | Family-walking on the client |
| `child_chunk_ids` | yes | **yes** | Same |
| `source_element_ids` | yes | **debatable** | Useful for doc-traceability tools, no harm exposing |
| `important_kwd` | yes (when enricher ran) | **yes** | UX win — show keywords inline |
| `question_kwd` | yes (when enricher ran) | **yes** | Same |
| `summary_kwd` | yes (table chunks) | **yes** | Same |
| `content_with_weight` | yes | **no** | Internal to embedding text builder; raw `content` is the public version |
| `embedding_model` | yes | **no** | Internal hygiene tag; surfaces on `DocumentResponse.collection` only if asked |
| `tenant_id` | yes | **no** | Already implied by the request's auth context |

**Recommendation.** Lock the public set as a `ChunkMetadata` Pydantic
model with explicit fields, plus a permissive `extra: dict[str, Any]`
field for forward-compat (so a new enrichment field doesn't break
clients but does flow through). Code:

```python
class ChunkMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")  # forward-compat

    chunk_strategy: str | None = None
    chunk_type: Literal["text", "table", "section"] | None = None
    page_number: int | None = None
    heading_path: list[str] = Field(default_factory=list)
    parent_chunk_id: str | None = None
    child_chunk_ids: list[str] = Field(default_factory=list)
    source_element_ids: list[str] = Field(default_factory=list)

    # enrichment-derived (present when the enrichers ran)
    important_kwd: list[str] | None = None
    question_kwd: list[str] | None = None
    summary_kwd: str | None = None
```

The projector at the API boundary explicitly drops
`content_with_weight`, `embedding_model`, `tenant_id` from the
output. One unit test asserts the exact public surface.

Without this, the API leaks whatever the chunker happens to write —
including future fields we haven't designed yet.

### 2.2 Score semantics — clients can't interpret

`scored_chunks[i].score: float`. Same field name across:

- `simple` retriever → cosine similarity, 0..1
- `hybrid` retriever → RRF rank fusion score, ~0.01..0.05 range
- with reranker → Cohere rerank score, 0..1

A client building a "show only high-confidence chunks" UI cannot
threshold a score they can't interpret. Three options:

**Option A — add `score_type` to the response.** One scalar field:

```json
{
  "scored_chunks": [...],
  "score_type": "rrf_hybrid",
  "request_id": "..."
}
```

`score_type` enum: `"cosine" | "rrf_hybrid" | "rrf_hybrid_reranked" |
"reranker"`. Ship now; clients ignore until they care.

**Option B — normalise scores to 0..1.** Plausible for cosine but
deeply lies for RRF (which has no upper bound by construction).
Don't do this.

**Option C — leave it unspecified.** What we have. Clients break in
silent ways.

**Recommendation:** Option A. ~5 lines of code. Defensible to add
*now* before any client codes against the unscaled value.

### 2.3 Timestamp precision — implementation lottery

`apis_design.md` § 2.2 says "ISO 8601 UTC with millisecond precision
and a trailing Z (`2026-04-26T08:14:32.512Z`)".

`datetime.isoformat()` in Python ships **microsecond** precision by
default:

```python
>>> datetime.utcnow().isoformat()
'2026-04-26T08:14:32.512987'                    # 6 digits, no Z
>>> datetime.utcnow().isoformat() + 'Z'
'2026-04-26T08:14:32.512987Z'                   # 6 digits + Z
```

Whatever ships first wins by default — millisecond OR microsecond.
Both are valid ISO 8601. But mixing them across endpoints is a
schema break.

**Recommendation.** One helper in `xrag/api/datetime_utils.py`:

```python
def utcnow_iso_ms() -> str:
    """Return ISO 8601 UTC with millisecond precision and trailing Z."""
    dt = datetime.now(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"
```

Every `created_at` / `updated_at` writer uses this. Unit test asserts
the format with a regex `^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$`.

Same helper used when reading SQLite TEXT timestamps back into
Pydantic `datetime` fields (parse with the same format). Round-trip
test.

### 2.4 Error envelope — Pydantic 422 leaks internals by default

FastAPI's default response on Pydantic validation failure:

```json
{
  "detail": [
    {
      "type": "string_too_long",
      "loc": ["body", "query"],
      "msg": "String should have at most 4000 characters",
      "input": "...the actual user input...",
      "ctx": {"max_length": 4000},
      "url": "https://errors.pydantic.dev/2.x/v/string_too_long"
    }
  ]
}
```

**Two problems:**

1. Shape disagrees with our error envelope (`{"error": {...}}`).
2. `input` field echoes user input back. If the input contains
   secrets the client mistakenly sent (token in query? PII in
   metadata?), we return it. *In dev tools.* *In logs.* Not great.

**Recommendation.** Custom `RequestValidationError` handler:

```python
@app.exception_handler(RequestValidationError)
async def validation_handler(request, exc):
    return JSONResponse(
        status_code=422,
        content={
            "error": {
                "code": "validation_error",
                "message": "Request body failed validation.",
                "request_id": request.state.request_id,
                "details": [
                    {
                        "field": ".".join(str(x) for x in e["loc"][1:]),
                        "code": e["type"],
                        "message": e["msg"],
                        # NB: 'input' deliberately omitted
                    }
                    for e in exc.errors()
                ],
            }
        },
    )
```

Unit test asserts no `input` field leaks. Same handler for
`pydantic.ValidationError` raised by our own code.

### 2.5 Cursor — must be versioned and validated

The plan says: `next_cursor = base64(JSON({"o": "<qdrant_offset>"}))`.

**Problem 1: tampering.** Cursor isn't signed; a malicious caller
can construct any `{"o": ...}` and feed it back. We pass it to
Qdrant directly. Fault-tolerant defensive parsing required (Qdrant
errors on bad offset → we return 400, not 500), but we should *also*
HMAC-sign the cursor so we know it came from us.

For Phase 1 internal-only this is overkill. Phase 2 must address it.
But the *format* should be future-proof now:

```json
{ "v": 1, "o": "abc123", "f": "doc_01HXY..." }
```

Where:
- `v`: schema version. Bump if the cursor structure changes.
- `o`: opaque offset.
- `f`: fingerprint — first 16 chars of `(tenant_id, document_id)`
  hash. Lets us detect "cursor from a different page context"
  (e.g. caller swaps `document_id` mid-pagination).

Phase 2 adds `s`: HMAC signature. The version bump (v=2) signals it.

**Problem 2: cursor stability.** Qdrant's scroll offset isn't
guaranteed stable across collection resets, and a `compact` operation
could shift it. In Phase 1 with a static `ready` document, this is
fine — but document the assumption in code.

**Recommendation.** Implement the v1 versioned format from day one.
Add a `parse_cursor` helper with explicit error → 400 mapping. Unit
test: tampered cursor returns 400, not 500.

### 2.6 Multipart upload spool — the hidden disk write

FastAPI's `UploadFile` uses `SpooledTemporaryFile` from `tempfile`.
Default spool size: **1 MB**. Anything larger gets written to `/tmp`
**before** our handler runs. So a 100 MB upload causes:

1. Client → uvicorn buffer → `/tmp/spool_xxxx` (1st write, ~100 MB).
2. Handler reads, computes sha256, copies → `data/api/uploads/...`
   (2nd write, ~100 MB).

Two disk writes per upload. Plus:

- `/tmp` in containers is often `tmpfs` capped at 64 MB. A 100 MB
  upload silently fails with `OSError: No space left on device`.
- `/tmp` permissions might be 1777 (anyone read). Briefly leaks the
  file to other process users.

**Recommendation.** Bypass the spool. Configure `UploadFile` to use
our `upload_dir` (it accepts a custom `tempfile` factory) OR stream
directly via `request.stream()` and write our own multipart parser.

Cheapest fix: set `RAG_API_TEMP_DIR=data/api/tmp` in `ApiSettings`,
configure `tempfile.tempdir` at startup so the spool lands in the
same volume as the final destination. Then the handler's `os.replace`
is atomic (same filesystem) and we don't double-write across volumes.

```python
# In lifespan:
import tempfile
api_settings.tmp_dir.mkdir(parents=True, exist_ok=True)
tempfile.tempdir = str(api_settings.tmp_dir)
```

Document the choice in `phase1.md` storage step.

---

## 3. Data model deltas to apply now

Five low-cost changes to `documents` schema and registry helpers
that close real gaps without crossing the Phase-1 / Phase-2 line.

### 3.1 Bound `error` to ~4 KB at write time

Today: `error TEXT` unbounded. A pipeline traceback is easily 10+ KB.
Hundreds of failed docs → an unbounded growth on a column we never
reset.

**Fix.**

```python
def _trunc(s: str, n: int = 4000) -> str:
    return s if len(s) <= n else s[: n - 3] + "..."

# in update_status:
"... error = ?, ..."
(_trunc(error),)
```

Don't put a CHECK constraint on the column — we don't want to crash
the *writer* when the *content* exceeds the bound. Just truncate
with an ellipsis.

### 3.2 Split `progress_pct` into stage + within-stage progress

Today the plan has a single `progress_pct INTEGER`. The mapping is:

```
parser     → 10%
chunk      → 50%
indexing   → 70..100% (driven by ProgressTick)
```

Two issues:

**Issue 1.** The pipeline emits `ProgressTick` for the indexing
stage with two sub-labels: `"embedding"` and `"storing"`
(`xrag/pipelines/indexing.py:155-196`). Naive math
`progress_pct = 70 + completed * 30 / total` resets back to 70 when
the second sub-stage starts. The bar **goes backwards** in the UI.

**Issue 2.** The single percent loses the qualitative info. "47%"
tells the user nothing about what's happening; "chunking: 47%" does.

**Fix.** Replace one column with two:

```sql
current_stage              TEXT,            -- 'parser' | 'chunk' | 'index' | NULL
current_stage_progress_pct INTEGER NOT NULL DEFAULT 0
                             CHECK (current_stage_progress_pct BETWEEN 0 AND 100),
```

Drop `progress_pct` (or keep it as a derived field computed in
`DocumentResponse`). API consumers get a clearer signal:

```json
{
  "status": "indexing",
  "current_stage": "index",
  "current_stage_progress_pct": 73,
  ...
}
```

`stage_started(parser)` → `current_stage='parser', pct=0`.
`progress_tick("embedding", c, t)` → `pct=c*100/t`.
`progress_tick("storing", c, t)` → reuse `pct=c*100/t` (now a
*storing* sub-stage, not indexing-overall — caller can tell from
the stage name).

Add `current_stage_label` only if a per-substage label is actually
useful for UX; otherwise stage + pct is enough.

### 3.3 Use SQLite's JSON1 instead of TEXT-parse-in-Python

Today: `metadata_json TEXT NOT NULL DEFAULT '{}'`. Reads parse with
`json.loads`. Filters on `metadata.*` (Phase 2) need to do
`json_extract` in SQL anyway, so we either build an in-Python filter
or use JSON1 from day one.

JSON1 is in stdlib `sqlite3` builds since Python 3.9 (effectively
universal now). It gives:

```sql
SELECT id FROM documents
WHERE tenant_id = ?
  AND json_extract(metadata_json, '$.doc_type') = '10-K'
ORDER BY created_at DESC;
```

The *column type* stays `TEXT` (SQLite has no `JSON` type), but the
operations on the value go through JSON1. Phase-2 Postgres `JSONB @>`
is a one-line swap.

**Fix.** Document the JSON1 dependency in `init_db` (probe with
`SELECT json_object('a',1)` — refuse to start if missing). Use
`json_extract` in `GET /v1/documents` filter implementation (Phase 2)
without rewriting Phase 1's storage shape.

### 3.4 Validate `tenant_id` regex in Phase 1, not just Phase 2

`database.md` § 12 lists the regex `^[a-z0-9_-]{1,64}$` as a Phase-2
addition. But:

- Phase 1 writes `tenant_id` to disk as a directory name
  (`data/api/uploads/{tenant_id}/{document_id}/`).
- Phase 1 stamps it on every Qdrant payload (forever — even after
  Phase 2 lands, those rows are stamped with whatever Phase 1
  accepted).

A caller passing `X-Tenant-ID: ../etc` in Phase 1 leaves a permanent
trail of garbage tenant IDs in Qdrant that no future schema change
will clean up cleanly.

**Fix.** Bring the regex forward. One middleware that:

```python
TENANT_RE = re.compile(r"^[a-z0-9_-]{1,64}$")

@app.middleware("http")
async def validate_tenant(request, call_next):
    tid = request.headers.get("x-tenant-id", "default")
    if not TENANT_RE.fullmatch(tid):
        return error_response(400, "invalid_request",
                              "X-Tenant-ID must match ^[a-z0-9_-]{1,64}$")
    request.state.tenant_id = tid
    return await call_next(request)
```

Cost: 10 lines, one test.

### 3.5 Persist ingest timing on the row

Today: no `ingest_started_at` / `ingest_finished_at`. We have
`created_at` (row-create) and `updated_at` (last-touch), but neither
captures wall-clock ingest duration cleanly:

- `created_at` = upload-received time. Includes queue wait.
- `updated_at` = last status change. Useless for "how long did it
  take to go from `parsing` to `ready`?".

**Fix.** Two small columns:

```sql
ingest_started_at  TEXT,    -- set when status moves to 'parsing'
ingest_finished_at TEXT,    -- set when status moves to 'ready' or 'failed'
```

Cost: ~15 minutes (two `UPDATE` clauses, two columns in
`DocumentResponse`). Pays back the first time anyone asks
"why is ingest slow".

---

## 4. RetrievalRequest / RetrievalResponse — small but real

### 4.1 Add `took_ms` to the response

```json
{
  "scored_chunks": [...],
  "score_type": "rrf_hybrid",
  "took_ms": 187,
  "request_id": "req_..."
}
```

Five lines. The client gets a self-reported timing without fishing
through HTTP timing data; we get a stable field name for our own
metrics later. Same field on `DocumentResponse.ingest_duration_ms`
(derived from § 3.5).

### 4.2 Echo the embedding model

Add `embedding_model` to the retrieval response:

```json
{
  "embedding_model": "text-embedding-3-small",
  ...
}
```

Reasons:
- The vector store stamps every chunk with `embedding_model`
  (`xrag/pipelines/indexing.py:142-147`). The retriever just queried
  one — surface it. Catches "I changed the embedding model and
  forgot to reindex" the day it happens.
- Phase 2 multi-tenant case: different tenants on different models.
  Caller's response tells them which one resolved.

### 4.3 Don't accept missing `query`

Today's Pydantic: `query: str = Field(min_length=1, max_length=4000)`.
Required, ≥1 char. Good. But also reject **whitespace-only** (a
common client bug):

```python
@field_validator("query")
@classmethod
def reject_blank(cls, v: str) -> str:
    if not v.strip():
        raise ValueError("query must contain non-whitespace characters")
    return v
```

Returns `400 invalid_request` with a clear message instead of
"retrieved 0 chunks because BM25 had nothing to match".

---

## 5. DocumentResponse — small but real

### 5.1 `mime` and `size_bytes` should be public

The plan's example response includes them. The Phase-1 § 5.2 schema
in `phase1.md` lists them. Good. Lock with a Pydantic model and a
test — they're useful for clients to display "10-K-2024.pdf · 4.6 MB"
without a separate HEAD request to the file (which we don't expose
in Phase 1).

### 5.2 `external_id` round-trip

Caller sends `external_id` on upload. We store it. We must echo it
**exactly**, not a normalised version. Specifically:

- Don't lowercase it.
- Don't strip whitespace.
- Don't reject Unicode (BMP only? Entire Unicode? Pick one — pick
  *all printable Unicode* and reject control chars + NUL).

Add a unit test that round-trips `external_id = "  My Doc / 2024  "`
unchanged. Adds five lines of validator + one test.

### 5.3 Don't expose internal `file_path`

The plan currently doesn't echo `file_path` on `DocumentResponse`.
Good — it leaks the on-disk layout. Pin this with a test
(`assert "file_path" not in response.json()`).

`run_id` and `collection` are different — they're useful debugging
hooks, no security concern. Keep them.

### 5.4 Add `size_bytes_pretty` (optional)

UX nice-to-have. Skip for Phase 1.

---

## 6. POST /v1/documents — multipart fields

### 6.1 `metadata` JSON shape — actually pin it

Plan: "Flat dict, ≤ 16 keys, scalar values: string, number, bool,
string[]". Asymmetric (string[] but not number[]). Cap differs from
Ragie (1000). Key validation absent.

**Recommendation — pin explicitly:**

```python
MetaScalar = str | int | float | bool
MetaValue = MetaScalar | list[MetaScalar]      # any-scalar arrays, mixed allowed
MetaKey = Annotated[str, StringConstraints(
    pattern=r"^[a-zA-Z][a-zA-Z0-9_]{0,62}$",   # snake-ish, ≤63 chars, leading letter
)]

class DocumentMetadata(RootModel[dict[MetaKey, MetaValue]]):
    @field_validator("root")
    @classmethod
    def cap(cls, v: dict) -> dict:
        if len(v) > 16:
            raise ValueError("metadata may have at most 16 keys")
        for key, val in v.items():
            if isinstance(val, str) and len(val) > 1024:
                raise ValueError(f"metadata['{key}'] exceeds 1024 chars")
            if isinstance(val, list):
                if len(val) > 32:
                    raise ValueError(f"metadata['{key}'] has > 32 entries")
                for item in val:
                    if isinstance(item, str) and len(item) > 256:
                        raise ValueError(f"metadata['{key}'] item exceeds 256 chars")
        return v
```

Why these specific bounds:
- 16 keys × 1024-char value ≤ 16 KB metadata blob — fits in the row,
  doesn't blow the row size for SQLite's default page.
- Phase 2 propagation into Qdrant payload: 16 keys × 256 char (list
  case) is acceptable on the payload index.
- Key pattern reserves namespace for our own future `_internal`
  keys (we'd use leading underscore).

If we want Ragie's 1000 — we don't, because we propagate into chunk
payload eventually and that scales the cost by chunk count.
Document the divergence.

### 6.2 `name` — sanitise without surprising the caller

The plan says "defaults to original filename". Original filename is
caller-controlled; we strip `..`, NUL, path separators before
storing. But the `name` field returned to the caller should round-
trip what they sent, not the sanitised file path.

Two columns:

```sql
name        TEXT NOT NULL,              -- caller's display name
file_name   TEXT NOT NULL,              -- sanitised filesystem name
```

`name` is what we echo; `file_name` is what's on disk. Separates
concerns and the caller never sees their `name` mangled.

### 6.3 `external_id` length and shape

Plan says "≤ 255 chars". Make it explicit in the Pydantic field:

```python
external_id: Annotated[
    str | None,
    StringConstraints(max_length=255, pattern=r"^[^\x00-\x1f]*$"),
] = None
```

Reject NUL + control chars (they cause SQLite issues and aren't
useful in any sane caller).

---

## 7. Status enum — one substantive question

The plan exposes 6 values: `pending → parsing → chunking → indexing
→ ready / failed`. The pipeline emits 4 stages: `parser → preprocess
→ chunk → index`.

`preprocess` is folded under `parsing`. **Is that the right call?**

Arguments for folding:

- Preprocess is fast (sub-second on most docs). Reporting it would
  often flash through.
- Internal-detail to the user.
- Ragie has more states than us; keeping ours minimal is a feature.

Arguments against folding:

- Ragie *does* expose preprocess-equivalent steps (`partitioning`,
  `partitioned`, `refined`).
- When preprocess fails (rare but happens — bad input dies during
  table normalisation), the user sees `parsing` failed but the parser
  itself succeeded. Confusing.
- Phase 2's per-stage timeout report needs to distinguish "parser
  timeout" from "preprocess timeout" anyway.

**Recommendation.** Fold for the *status* field but NOT for the
`current_stage` field (§ 3.2). User sees:

- `status = "parsing"` (the umbrella state)
- `current_stage = "preprocess"` (the actual sub-step)

Best of both. No new top-level state, no info loss.

---

## 8. Vector-store consistency invariants

The registry says `documents.chunk_count = 142`. Qdrant has 142
points with `doc_id = X`. **The two are not enforced to agree.**
Possible drifts:

- Indexing succeeded but the registry update failed → row
  `chunking`, Qdrant has chunks. Phase 1 sees a stuck-`chunking` row;
  Phase 2 reconciliation cron eventually marks it `failed`.
- Vector-store wipe (developer ran `rm -rf data/qdrant_db`) → registry
  says `ready`, retrieval returns 0.
- Tenant-ID mismatch (chunk stamped with old tenant; row tagged with
  new tenant) → invisible drift.

**Phase-1 mitigations:**

1. **Self-check at status-`ready` time.** After
   `run_ingest_pipeline` returns, do one
   `vector_store.scroll(filter={"doc_id": id, "tenant_id": t}, limit=1)`
   to confirm the chunks are visible. If not, mark `failed` with
   `error = "indexed but not retrievable"`. Cost: ~5 lines, one
   round-trip.

2. **Readiness probe pings the configured collection.** P0-E in the
   review already does this for the collection. Extend with a count
   sanity if the collection is small enough.

Phase 2 owns the proper reconciliation cron.

---

## 9. Concrete schema deltas (the actionable summary)

Apply before any code lands.

### 9.1 In `apis_design.md`

- [ ] Replace `filter.document_ids` examples with the operator-style
      `filter.document_id` with `$eq` / `$in`.
- [ ] Pin Phase-1 supported subset: bare-scalar shorthand + `$eq` +
      `$in` for `document_id` only. Document explicit 400 for
      anything else.
- [ ] Add `score_type` to `RetrievalResponse`.
- [ ] Add `took_ms` to `RetrievalResponse`.
- [ ] Add `embedding_model` to `RetrievalResponse`.
- [ ] Document timestamp format with millisecond precision and the
      regex it matches.
- [ ] Document the `ChunkMetadata` exact public field set (§ 2.1).
- [ ] Document the cursor format `{"v":1, "o":..., "f":...}` and
      tampering / 400 mapping.
- [ ] Document `metadata` value bounds (16 keys, 1024 string,
      32-array, 256 array-item).
- [ ] Document `external_id` max-length and control-char rejection.

### 9.2 In `database.md` and `schema.sql`

- [ ] Add `content_hash TEXT` (already covered in `phase1_review.md`
      P0-H; reaffirmed).
- [ ] Replace `progress_pct` with `current_stage TEXT,
      current_stage_progress_pct INTEGER`.
- [ ] Add `ingest_started_at TEXT, ingest_finished_at TEXT`.
- [ ] Make `external_id` index `UNIQUE` (covered in P0-G; reaffirmed).
- [ ] `name` (display) vs `file_name` (sanitised on-disk) split.
- [ ] Document JSON1 dependency in `init_db`.

### 9.3 In `phase1.md`

- [ ] Step 2: `ApiSettings` adds `tmp_dir`, `cors_origins`,
      `max_json_body_kb`.
- [ ] Step 3: schema changes from § 9.2.
- [ ] Step 5: lifespan sets `tempfile.tempdir = api_settings.tmp_dir`
      (multipart spool fix § 2.6).
- [ ] Step 5: `tenant_id` regex middleware (§ 3.4).
- [ ] Step 5: custom `RequestValidationError` handler (§ 2.4).
- [ ] Step 7c: chunk-count self-check after ingest (§ 8.1).
- [ ] New step: pin DTO models (`DocumentResponse`, `ChunksPage`,
      `ChunkMetadata`, `RetrievalRequest`, `RetrievalResponse`,
      `DocumentMetadata`) with explicit fields, `model_config =
      ConfigDict(extra="forbid")` on requests / `extra="allow"` on
      chunk metadata. Add `tests/unit/api/test_dto_shapes.py`
      asserting OpenAPI matches the documented examples.

### 9.4 Total cost

| Bucket | Estimate |
|---|---|
| Resolve filter naming + parser whitelist | 1 h |
| Chunk metadata projection model + tests | 0.5 h |
| Score type + took_ms + embedding_model | 0.25 h |
| Timestamp helper + tests | 0.25 h |
| Validation handler | 0.5 h |
| Cursor v1 format | 0.25 h |
| Multipart spool fix | 0.25 h |
| Schema changes (current_stage, ingest timing, name/file_name) | 0.5 h |
| Tenant_id regex middleware | 0.25 h |
| Self-check at status-ready | 0.25 h |
| DTO shape pin + OpenAPI test | 0.5 h |
| **Total** | **~4.5 h** |

Half a day. None of this is implementation; it's nailing down the
contract before implementation. Skipping it pushes the same work
into the implementation week, where it lands as schema-breaking PRs.

---

## 10. Things I considered and rejected

Worth recording so we don't relitigate in code review.

- **Versioned schemas via `Accept-Version` header.** Overkill for
  Phase 1. `/v1` URL prefix is enough.
- **JSON-LD or HAL for hypermedia links.** Adds vocabulary nobody on
  the team will actively use.
- **GraphQL-style field selection** (`?fields=id,status`). Adds a
  parser and a test matrix. Phase 2 if a real bandwidth case appears.
- **Webhook-on-ready in Phase 1.** Listed in master plan future work.
  Polling is fine for an API that runs alongside its consumers.
- **PUT idempotency via client-supplied `id`.** Caller-driven
  document IDs are useful but conflict with our ULID format and the
  Stripe-style server-allocates-IDs conventions. `external_id` covers
  the dedup case.
- **Field renames at the wire** (`text` → `content`, `index` →
  `chunk_index`) — debated, kept the renames. The internal names
  leak implementation detail (e.g. `chunk_index` reads strangely
  next to a chunk's `id` that already encodes the same number).

---

## 11. Final word

The plan is solid at the architecture level. The schema layer is
where the bills come due — once a client codes against
`{"document_ids": [...]}` and we ship `{"document_id": {"$in": ...}}`,
we either eat the migration or add a legacy alias. **Resolve all
schema issues before the first DTO Pydantic model lands.**

The 4.5 h of contract work above prevents ~3–4 days of compatibility
work later. Same trade-shape as the Phase-1-vs-Phase-2 review: pay
small now, save big later.
