# Pipeline & Core Changes — Backing the Two Phase-1 Endpoints

> Concrete plan for code changes in `src/pipelines/`, `src/core/`,
> `src/models/`, and the new `src/api/services/` that the two
> Phase-1 endpoints need. Companion to [`phase1.md`](phase1.md);
> consumes findings from [`phase1_review.md`](phase1_review.md) and
> [`schema_review.md`](schema_review.md).
>
> Scope: `POST /v1/documents` and `POST /v1/retrievals`.
> `GET /v1/documents/{id}` and `GET /v1/documents/{id}/chunks` ride
> on the same machinery — covered briefly in § 7.

---

## TL;DR

The two endpoints share ~95% of existing pipeline code. The work
splits cleanly into:

1. **Three refactor-lifts in `src/pipelines/` and `src/core/`** —
   each is small, each has its own commit, each is dependency-free
   for the others. Lift `_apply_pipeline_filter`; add
   `BaseVectorStore.scroll`; add a `score_type` class attribute on
   retrievers.
2. **Three contract tightenings in `src/pipelines/ingest.py` and
   `src/pipelines/indexing.py`** — per-stage timeout wrapping,
   ingest result with `chunk_count` confirmation, and a forward-
   compat hook for cancellation tokens (Phase 2).
3. **New code in `src/api/services/`** — two services
   (`IngestService`, `RetrievalService`), one filter parser, one
   chunk projector. ~400 LOC total, all wrapping existing primitives.

**No core retrieval / chunking logic changes.** Re-evaluating
chunkers, retrievers, or rerankers is out of scope for the API
work — they are already the right abstractions.

Total budget: **~10 hours** of pipeline/core work + the API service
wiring already in [`phase1.md`](phase1.md).

---

## 1. Inventory: what exists, what changes

### 1.1 `POST /v1/documents` call site

Today: `run_ingest_pipeline(IngestRequest)` at
`src/pipelines/ingest.py:45`.

| Need | Status | Action |
|---|---|---|
| Build `AppConfig` programmatically (no YAML) | ✅ — `IngestRequest.config: AppConfig` | None |
| Replace `sources` with one staged file | ✅ — clone config in API layer | None (API layer) |
| Override `tenant_id` per request | ✅ — `IngestRequest.tenant_id` | None |
| Override `output_dir` per request | ✅ — `IngestRequest.output_dir` | None |
| Per-stage status callbacks | ✅ — `on_event` emits `StageStarted/Completed` | None |
| Within-stage progress callbacks | ✅ — `ProgressTick` events | None |
| **Per-stage timeouts** | ❌ — pipeline runs to completion or hangs | Add a wrapper, see § 4.1 |
| **Cancellation token** (Phase 2 ready) | ❌ — no plumbing | Add hook, see § 4.2 |
| **Indexing self-check** (chunks visible after ingest) | ❌ | Add to `run_indexing_pipeline`, see § 4.3 |
| **Strict source error semantics** (one source per request) | ⚠️ — `strict=False` collects errors; one-source case wants raise | Document API uses `strict=True` |

The pipeline itself **does not change shape**. The contract is
already right; we are tightening behaviour and adding two narrow
hooks.

### 1.2 `POST /v1/retrievals` call site

Today: `run_retrieval(retriever, reranker, query, retrieval_config)`
at `src/pipelines/helpers.py:122`.

| Need | Status | Action |
|---|---|---|
| Reuse retriever across requests | ✅ — `HybridRetriever.warmup()` already supports it | API holds a singleton, see § 6.2 |
| Embed query once per request | ✅ — handled inside `retriever.retrieve()` | None |
| Tenant-id filter always applied | ⚠️ — only via `_apply_pipeline_filter` private to `rag_query.py` | **Lift to `helpers.py`** (refactor 1) |
| Per-request `top_k` override | ✅ — `retrieval_config.options["top_k"]` | None (mutate cloned config) |
| Per-request reranker on/off | ✅ — `RetrievalConfig.effective_reranker` + `enable` flag | None |
| **`score_type` signal in response** | ❌ — retrievers don't expose which algorithm they used | Add class attr (refactor 3) |
| **`took_ms` on response** | ❌ — `@traceable` wraps timing but doesn't surface it | Time at the API service layer, see § 6.2 |
| **`embedding_model` on response** | ⚠️ — present in chunk payloads (`src/pipelines/indexing.py:142`) | Project out at API layer |
| **Filter expression (Mongo-style)** | ❌ — vector store accepts a flat dict only | Parse + translate, see § 6.3 |
| **`document_id` filter** | ✅ — already supported via `pipeline.doc_ids` → `_apply_pipeline_filter` | Wire from request |

Two real gaps (`score_type`, filter parser); the rest is wiring.

### 1.3 `GET /v1/documents/{id}/chunks` call site

Today: no path. `BaseVectorStore` exposes `get_all()` only —
unfiltered, unpaginated, full collection walk.

| Need | Status | Action |
|---|---|---|
| Filter by `(tenant_id, doc_id)` | ❌ | **Add `BaseVectorStore.scroll`** (refactor 2) |
| Pagination cursor | ❌ | Provided by Qdrant scroll offset |
| Field projection | ❌ | API layer (see § 6.4) |

---

## 2. Refactor 1 — lift `_apply_pipeline_filter`

**File:** `src/pipelines/rag_query.py:21-35` → `src/pipelines/helpers.py`.

### 2.1 What

Today (`rag_query.py:21-35`) — private helper that mutates
`retrieval_config.options["filter"]` in place to add `tenant_id` and
`doc_ids`:

```python
def _apply_pipeline_filter(retrieval_config, config):
    pipeline = config.pipeline
    existing = dict(retrieval_config.options.get("filter") or {})
    existing.setdefault("tenant_id", pipeline.tenant_id)
    if pipeline.doc_ids and "doc_id" not in existing:
        existing["doc_id"] = list(pipeline.doc_ids)
    retrieval_config.options["filter"] = existing
```

### 2.2 New shape

Public, in `src/pipelines/helpers.py`, takes the two relevant fields
directly (so callers without an `AppConfig` can use it):

```python
def apply_pipeline_filter(
    retrieval_config: RetrievalConfig,
    *,
    tenant_id: str,
    doc_ids: list[str] | None = None,
) -> None:
    """Merge tenant_id (always) and doc_ids (optional) into the
    retriever's options.filter dict. Caller-supplied filter keys win.
    """
    existing = dict(retrieval_config.options.get("filter") or {})
    existing.setdefault("tenant_id", tenant_id)
    if doc_ids and "doc_id" not in existing:
        existing["doc_id"] = list(doc_ids)
    retrieval_config.options["filter"] = existing
```

### 2.3 Call sites

Three existing callers, one new:

- `src/pipelines/rag_query.py:63`: replace `_apply_pipeline_filter(
  retrieval_config, config)` → `apply_pipeline_filter(retrieval_config,
  tenant_id=config.pipeline.tenant_id, doc_ids=config.pipeline.doc_ids)`.
- `src/pipelines/rag_query.py:119`: same.
- **`src/pipelines/eval_run.py:91`**: same — this file imports
  `_apply_pipeline_filter` directly from `rag_query` and calls it.
  Must be updated in the same commit as `rag_query.py` (or add a
  one-cycle backwards-compat alias
  `_apply_pipeline_filter = apply_pipeline_filter` in `rag_query.py`
  if a separate eval PR is preferred — remove the alias in the
  following commit).
- New API site: `src/api/services/retrieval.py` (§ 6.2).

### 2.4 Tests

`tests/unit/pipelines/test_helpers.py::test_apply_pipeline_filter`:
- Empty options gets tenant_id added.
- doc_ids appended when present.
- Caller-supplied tenant_id is preserved.
- Caller-supplied doc_id wins over pipeline doc_ids (`setdefault` /
  `not in` semantics).

**Cost:** 0.5 h (lift + 4 unit tests + update 3 call sites).

---

## 3. Refactor 2 — `BaseVectorStore.scroll`

**Files:** `src/core/vector_store/base.py`,
`src/core/vector_store/qdrant.py`,
`src/core/vector_store/chroma.py`.

### 3.1 New abstract method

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

        Args:
            filter: Same dict shape used by ``query(options=...)``.
                Scalar values are equality, lists are IN. ``None`` =
                no filter.
            limit: Max chunks per page (1 ≤ limit ≤ 200).
            cursor: Opaque continuation token from a prior call;
                ``None`` for the first page.

        Returns:
            Tuple of (chunks, next_cursor). ``next_cursor`` is
            ``None`` when exhausted.
        """
```

### 3.2 Cursor format (versioned, per § 2.5 of `schema_review.md`)

```python
import base64, json, hashlib

def encode_cursor(*, offset: Any, fingerprint: str | None = None) -> str:
    payload = {"v": 1, "o": offset}
    if fingerprint is not None:
        payload["f"] = fingerprint
    raw = json.dumps(payload, separators=(",", ":")).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

def decode_cursor(cursor: str) -> dict:
    pad = "=" * (-len(cursor) % 4)
    raw = base64.urlsafe_b64decode(cursor + pad)
    obj = json.loads(raw)
    if obj.get("v") != 1:
        raise ValueError(f"unsupported cursor version: {obj.get('v')}")
    return obj
```

Lives in `src/core/vector_store/cursor.py` (shared by Qdrant + Chroma
implementations).

### 3.3 Qdrant implementation

```python
def scroll(self, *, filter, limit, cursor):
    qdrant_filter = _build_qdrant_filter(filter)
    offset = decode_cursor(cursor)["o"] if cursor else None

    points, next_offset = self._client.scroll(
        collection_name=self._collection_name,
        scroll_filter=qdrant_filter,
        limit=limit,
        offset=offset,
        with_payload=True,
        with_vectors=False,
    )
    chunks = [dict(p.payload or {}) for p in points]
    next_cursor = encode_cursor(offset=next_offset) if next_offset else None
    return chunks, next_cursor
```

`_build_qdrant_filter` already exists at
`src/core/vector_store/qdrant.py:242` — reused unchanged.

### 3.4 Chroma implementation

Chroma has no native cursor token; we use integer offset and bake it
into the cursor:

```python
def scroll(self, *, filter, limit, cursor):
    offset = int(decode_cursor(cursor)["o"]) if cursor else 0
    where = _build_chroma_filter(filter)
    result = self._collection.get(
        where=where, limit=limit, offset=offset,
        include=["metadatas", "documents"],
    )
    chunks = [...]                                  # zip metadatas + documents
    next_cursor = (
        encode_cursor(offset=offset + len(chunks))
        if len(chunks) == limit else None
    )
    return chunks, next_cursor
```

Document the offset-cursor caveat: insertions during pagination can
shift the page. Acceptable for our use case (paging chunks of a
`ready` document whose chunk set is frozen).

### 3.5 Tests

`tests/unit/vector_store/test_qdrant_scroll.py`:
- 5-chunk fixture, `limit=2` → walks (2, 2, 1) and stops with
  `next_cursor=None`.
- Tenant-scoped filter excludes chunks under another tenant.
- doc_id filter excludes other docs.
- Tampered cursor (`"hello"`) raises `ValueError`; API layer maps to
  400.

`tests/unit/vector_store/test_chroma_scroll.py`: mirror tests.

`tests/unit/vector_store/test_cursor.py`:
- Encode → decode round-trip.
- Decoder rejects `v != 1`.
- Decoder rejects non-base64 garbage with `ValueError` (not a 500).

**Cost:** 2 h (new method + Qdrant + Chroma + cursor helpers + 9 tests).

---

## 4. Pipeline contract tightenings

### 4.1 Per-stage timeouts

**File:** `src/pipelines/ingest.py`.

Today the pipeline runs each stage synchronously with no time bound.
We add an outer wrapper, **not** in `run_ingest_pipeline` itself
(keeps the library callable purely synchronous), but as a helper
the API service uses:

```python
# src/pipelines/ingest_runner.py  (new file)

@dataclass
class StageTimeouts:
    parser: float = 600
    chunk: float  = 120
    index: float  = 600

def run_ingest_with_timeouts(
    request: IngestRequest,
    timeouts: StageTimeouts,
) -> IngestResult:
    """Wrap run_ingest_pipeline with per-stage timeouts.

    Internally re-orchestrates the four stages so each can be
    timeout-isolated. Same return shape as run_ingest_pipeline.
    Raises StageTimeout(stage_name, elapsed_seconds) on overrun.
    """
```

**Implementation choice.** Two paths:

- **Path A (recommended):** decompose into the four per-stage
  pipelines (`run_parser_pipeline`, `run_parser_preprocess_pipeline`,
  `run_chunk_prepare_pipeline`, `run_indexing_pipeline`) and wrap
  each with `concurrent.futures.ThreadPoolExecutor.submit(...).result(timeout=...)`.
  This is what `run_ingest_pipeline` already does internally;
  we expose the same dispatch with timeouts.
- **Path B:** wrap `run_ingest_pipeline` as one unit with a single
  total timeout. Simpler but loses per-stage attribution.

Pick Path A — the API's status-update mapping already understands
per-stage events; honour the same boundary in failure mode.

### 4.2 Cancellation token (Phase 2 hook)

**File:** `src/models/ingest.py`.

Add (now, behind a default of None):

```python
class IngestRequest(BaseModel):
    ...
    cancel_token: Callable[[], bool] | None = None
    """Phase-2 hook. Pipeline polls this between stages; if it
    returns True, raises CancelledError. Phase 1 does not wire it."""
```

Pipeline check (`src/pipelines/ingest.py`, between stages):

```python
def _check_cancelled(req: IngestRequest) -> None:
    if req.cancel_token and req.cancel_token():
        raise IngestCancelled("ingest cancelled by caller")
```

Called after each `_emit(StageCompleted(...))`. Cost: 5 lines, no
behaviour change for current callers because `cancel_token` defaults
to `None`. Phase 2's queue worker wires it to a Redis key.

### 4.3 Indexing self-check

**Placement (amended — Option A):** `src/api/services/ingest.py` —
**not** `src/pipelines/indexing.py`.

> **Why:** `tests/unit/test_indexing_pipeline.py` uses `MagicMock()`
> for the vector store in all ~10 tests (lines 32, 76, 114, 155, 189,
> 226, 268, 314, 348, 381). Adding a `vector_store.scroll(...)` call
> inside `run_indexing_pipeline` breaks every one of those tests with
> `TypeError: cannot unpack non-iterable MagicMock object`. The
> verification is genuinely an API-layer post-condition — the library
> function's contract is to index; whether the index is externally
> visible is a service-level concern that belongs in the caller.

`_verify_visible` is defined in `src/api/services/ingest.py` and
called from `IngestService.run()` after the ingest result is received,
before writing the terminal `ready` status row:

```python
def _verify_visible(
    vector_store: BaseVectorStore,
    *,
    tenant_id: str,
    doc_id: str,
    expected_count: int,
) -> int:
    """Confirm at least one chunk is retrievable under
    (tenant_id, doc_id). Returns observed count from a small scroll.
    Raises IndexingVerificationError if zero rows visible and
    expected_count > 0 — almost always a tenant_id/doc_id mismatch.
    """
    chunks, _ = vector_store.scroll(
        filter={"tenant_id": tenant_id, "doc_id": doc_id},
        limit=1,
        cursor=None,
    )
    if not chunks and expected_count > 0:
        raise IndexingVerificationError(
            f"indexed {expected_count} chunks but none visible under "
            f"(tenant_id={tenant_id!r}, doc_id={doc_id!r})"
        )
    return len(chunks)
```

Costs one Qdrant round-trip per ingest; negligible vs embed cost.

Tests (in `tests/unit/api/test_services_ingest.py` — **zero changes
to `tests/unit/test_indexing_pipeline.py`**):
- Happy path: indexed → `_verify_visible` returns 1 → row transitions
  to `ready`.
- Verification miss: monkeypatch `scroll` to return `([], None)` →
  `status=failed`, error contains "none visible under".

**Cost (4.1 + 4.2 + 4.3):** 2 h.

---

## 5. Refactor 3 — retriever `score_type` signal

**Files:** `src/core/retrieval/base.py`,
`src/core/retrieval/simple.py`,
`src/core/retrieval/hybrid.py`.

### 5.1 Add class attribute on `BaseRetriever`

```python
class BaseRetriever(ABC):
    SCORE_TYPE: ClassVar[str] = "unknown"
    """Stable identifier of the score scale this retriever produces.
    One of: 'cosine', 'rrf_hybrid', 'rrf_hybrid_reranked', 'reranker'.
    """
```

### 5.2 Implementations

```python
class SimpleRetriever(BaseRetriever):
    SCORE_TYPE = "cosine"

class HybridRetriever(BaseRetriever):
    SCORE_TYPE = "rrf_hybrid"
```

The "reranked" variant comes from runtime composition, not a class
— `run_retrieval` returns `rrf_hybrid_reranked` or `reranker` when a
reranker post-processes hits. We capture this in the API service:

```python
def _resolve_score_type(retriever, used_reranker: bool) -> str:
    base = retriever.SCORE_TYPE
    if used_reranker:
        return f"{base}_reranked" if base.startswith("rrf_") else "reranker"
    return base
```

### 5.3 Tests

- Each retriever subclass declares `SCORE_TYPE`.
- `_resolve_score_type` produces expected enum strings for the four
  base × reranked combinations.

**Cost:** 0.25 h.

---

## 6. New API services and helpers

### 6.1 IngestService — `src/api/services/ingest.py`

Wraps `run_ingest_with_timeouts` (§ 4.1) inside a
`BackgroundTaskQueue` job and threads `IngestEvent`s into registry
updates.

```python
class IngestService:
    def __init__(
        self,
        *,
        api_settings: ApiSettings,
        base_config: AppConfig,
        settings: Settings,
    ) -> None: ...

    def run(self, document_id: str, tenant_id: str) -> None:
        """Background task body. Opens its own SQLite connection,
        clones config, runs ingest, updates row at every transition.
        """
```

Implementation notes:

- Opens its own `sqlite3.Connection` (SQLite Connection is not
  thread-safe across threads; route handlers cannot share with us).
- Uses `apply_pipeline_filter` only for retrieval — ingest does not
  call it.
- On every `IngestEvent`:
  - `stage_started(parser)` → status=`parsing`, current_stage=`parser`.
  - `stage_started(preprocess)` → current_stage=`preprocess` (status
    stays `parsing`).
  - `stage_started(chunk)` → status=`chunking`, current_stage=`chunk`.
  - `stage_started(index)` → status=`indexing`, current_stage=`index`.
  - `progress_tick(stage, c, t)` → `current_stage_progress_pct = c*100/t`.
  - `source_failed(...)` → terminal `failed`, `error` populated.
- Catches `StageTimeout`, `IndexingVerificationError`,
  generic `Exception` → status=`failed`, `error=truncate(str(exc))`.
- On success: `chunk_count` from `IngestResult.indexing.chunk_count`,
  `run_id` from `IngestResult.run_id`, `collection` from
  `IngestResult.collection_name`, `ingest_finished_at = utcnow_iso_ms()`.

Tests (`tests/unit/api/test_services_ingest.py`):
- Happy path: in-memory Qdrant, tiny PDF fixture, full transition
  trace.
- Stage timeout: monkeypatch `run_parser_pipeline` to sleep > timeout
  → status=`failed`, error contains "timeout in stage parser".
- Verification miss: monkeypatch `_verify_visible` to raise →
  status=`failed`, error contains "none visible under".
- Crash: monkeypatch indexing to raise `RuntimeError` → status=`failed`.

### 6.2 RetrievalService — `src/api/services/retrieval.py`

Lazy singleton. Built on first request behind `threading.Lock`. Same
shape as the master plan, refined to use the lifted helper and the
new `score_type` signal.

```python
class RetrievalService:
    def __init__(self, *, base_config: AppConfig, settings: Settings) -> None:
        self._base = base_config
        self._settings = settings
        self._embedding = build_embedding(base_config.embedding)
        self._vector_store = build_vector_store(base_config.vector_store)
        self._retriever = build_retriever(
            base_config.retrieval, self._embedding, self._vector_store
        )
        self._reranker = (
            build_reranker(base_config.retrieval.reranker)
            if base_config.retrieval.reranker is not None else None
        )
        if hasattr(self._retriever, "warmup"):
            self._retriever.warmup()

    def retrieve(
        self,
        *,
        query: str,
        tenant_id: str,
        top_k: int | None,
        doc_id_filter: list[str] | None,   # already parsed
        rerank: bool | None,
    ) -> RetrievalResult:
        cfg = self._base.retrieval.model_copy(deep=True)
        cfg.options = dict(cfg.options)
        if top_k is not None:
            cfg.options["top_k"] = top_k

        apply_pipeline_filter(cfg, tenant_id=tenant_id, doc_ids=doc_id_filter)

        rr = self._reranker if (rerank if rerank is not None
                                  else bool(cfg.effective_reranker)) else None

        started = time.perf_counter()
        chunks = run_retrieval(self._retriever, rr, query, cfg)
        took_ms = int((time.perf_counter() - started) * 1000)

        embedding_model = (
            chunks[0].get("embedding_model")
            if chunks else self._base.embedding.options.get("model")
        )
        score_type = _resolve_score_type(self._retriever, used_reranker=rr is not None)

        return RetrievalResult(
            chunks=chunks,
            score_type=score_type,
            embedding_model=embedding_model,
            took_ms=took_ms,
        )
```

`RetrievalResult` lives in `src/api/services/retrieval.py` next to
the service. Caller (route handler) projects it into the wire DTO.

Tests (`tests/unit/api/test_services_retrieval.py`):
- Tenant filter applied (a chunk under tenant B is never returned).
- doc_id filter applied (`["doc_a"]` excludes `doc_b`).
- `rerank=False` skips reranker; `rerank=True` invokes it.
- `top_k` respected.
- `score_type="cosine"` for SimpleRetriever; `"rrf_hybrid"` for
  HybridRetriever; `"rrf_hybrid_reranked"` when reranker active.
- `took_ms` is positive and < 1 000 for the in-memory test.
- Empty result still carries `embedding_model` from base config.

### 6.3 Filter parser — `src/api/filters.py`

Phase-1 minimal Mongo-style parser. Supports exactly:

```jsonc
{ "document_id": "doc_x" }                          // bare-scalar shorthand
{ "document_id": { "$eq": "doc_x" } }
{ "document_id": { "$in": ["doc_a", "doc_b"] } }
```

Anything else → `400 invalid_request`.

```python
ALLOWED_OPERATORS = {"$eq", "$in"}
ALLOWED_FIELDS    = {"document_id"}

class FilterError(ValueError):
    code = "invalid_request"

def parse_retrieval_filter(filter_obj: dict | None) -> list[str] | None:
    """Parse the Phase-1 filter subset, return doc_id list (or None).

    Phase 1 reduces the entire filter expression to a list[str] of
    document IDs, which the existing apply_pipeline_filter consumes.
    Phase 2 expands this to a tree → vector-store filter dict.
    """
    if not filter_obj:
        return None

    if set(filter_obj.keys()) - ALLOWED_FIELDS:
        raise FilterError(
            f"unsupported filter fields: "
            f"{sorted(set(filter_obj.keys()) - ALLOWED_FIELDS)}. "
            f"Phase 1 supports: {sorted(ALLOWED_FIELDS)}."
        )

    val = filter_obj["document_id"]

    # Bare scalar = $eq sugar
    if isinstance(val, str):
        return [val]

    if not isinstance(val, dict):
        raise FilterError("filter.document_id must be string or operator dict")

    op_keys = set(val.keys())
    if op_keys - ALLOWED_OPERATORS:
        raise FilterError(
            f"unsupported operators: {sorted(op_keys - ALLOWED_OPERATORS)}. "
            f"Phase 1 supports: {sorted(ALLOWED_OPERATORS)}."
        )
    if len(op_keys) != 1:
        raise FilterError("filter.document_id requires exactly one operator")

    op = next(iter(op_keys))
    if op == "$eq":
        if not isinstance(val["$eq"], str):
            raise FilterError("$eq value must be a string")
        return [val["$eq"]]
    if op == "$in":
        items = val["$in"]
        if not isinstance(items, list) or not items:
            raise FilterError("$in value must be a non-empty array")
        if not all(isinstance(x, str) for x in items):
            raise FilterError("$in items must be strings")
        return list(items)

    raise FilterError(f"operator {op} unreachable")  # belt-and-braces
```

Tests (`tests/unit/api/test_filters.py`):
- All three valid shapes parse correctly.
- Unknown field, unknown operator, multiple operators, empty `$in`,
  non-string item, wrong type — each raises `FilterError`.

### 6.4 Chunk projector — `src/api/projections.py`

Convert internal chunk dicts to wire DTOs at the API boundary. One
function each for retrievals (with `score`) and chunk listing.

```python
class ChunkMetadata(BaseModel):
    model_config = ConfigDict(extra="allow")          # forward-compat
    chunk_strategy: str | None = None
    chunk_type: Literal["text", "table", "section"] | None = None
    page_number: int | None = None
    heading_path: list[str] = Field(default_factory=list)
    parent_chunk_id: str | None = None
    child_chunk_ids: list[str] = Field(default_factory=list)
    source_element_ids: list[str] = Field(default_factory=list)
    important_kwd: list[str] | None = None
    question_kwd: list[str] | None = None
    summary_kwd: str | None = None

# Fields explicitly stripped from public output:
_INTERNAL_FIELDS = {
    "content_with_weight", "embedding_model", "tenant_id",
    "score",                   # promoted to top-level for retrieval responses
    "chunk_id", "doc_id",      # promoted/renamed to top-level
    "content",                 # renamed to "text"
    "chunk_index",             # renamed to "index" (when present)
}

def project_chunk(chunk: dict, *, include_score: bool = False) -> dict:
    """Project an internal chunk dict to the public wire shape.
    Returns a dict; route handler validates with ScoredChunk /
    ChunkRecord Pydantic models.
    """
    chunk_id = str(chunk["chunk_id"])
    doc_id   = str(chunk.get("doc_id") or "")
    text     = chunk.get("content_with_weight") or chunk.get("content", "")
    # extract index from chunk_id "{doc}:chunk:{n}"
    try:
        index = int(chunk_id.rsplit(":", 1)[-1])
    except ValueError:
        index = chunk.get("chunk_index", 0)

    metadata_dict = {k: v for k, v in chunk.items() if k not in _INTERNAL_FIELDS}
    metadata = ChunkMetadata.model_validate(metadata_dict).model_dump(exclude_none=True)

    out = {
        "id":          chunk_id,
        "document_id": doc_id,
        "index":       index,
        "text":        text,
        "metadata":    metadata,
    }
    if include_score:
        out["score"] = float(chunk.get("score") or 0.0)
    return out
```

Tests (`tests/unit/api/test_projections.py`):
- Round-trip: a chunk built by `SectionTableChunker` projects to a
  shape that validates against `ScoredChunk` / `ChunkRecord`.
- Internal fields (`embedding_model`, `tenant_id`,
  `content_with_weight`) are absent from the output.
- Forward-compat: a chunk with a future field `mystery_field` flows
  through under `metadata` (not stripped).
- `index` extraction handles `chunk_id` formats with and without
  the `:chunk:` infix.

**Cost (6.1 + 6.2 + 6.3 + 6.4):** 4 h.

---

## 7. The two read-only endpoints (briefly)

### 7.1 `GET /v1/documents/{id}`

No pipeline code involved — pure registry read + projector.

```python
def doc_row_to_response(row: DocumentRow) -> DocumentResponse:
    return DocumentResponse(
        id=row.id, tenant_id=row.tenant_id, external_id=row.external_id,
        name=row.name, mime=row.mime, size_bytes=row.size_bytes,
        status=row.status, current_stage=row.current_stage,
        current_stage_progress_pct=row.current_stage_progress_pct,
        chunk_count=row.chunk_count,
        metadata=json.loads(row.metadata_json or "{}"),
        error=row.error, run_id=row.run_id, collection=row.collection,
        ingest_started_at=row.ingest_started_at,
        ingest_finished_at=row.ingest_finished_at,
        created_at=row.created_at, updated_at=row.updated_at,
    )
```

Lives in `src/api/projections.py` next to `project_chunk`. No new
pipeline / core code.

### 7.2 `GET /v1/documents/{id}/chunks`

Uses `BaseVectorStore.scroll` (refactor 2). The route handler:

1. Confirm row exists and `status == "ready"` (else 404 / 409).
2. Build filter `{"tenant_id": X, "doc_id": id}`.
3. `chunks, next_cursor = vector_store.scroll(filter=..., limit=ps, cursor=c)`.
4. Sort by extracted `index` (Qdrant scroll is insertion-order; we
   sort to make the contract honest if Qdrant ever changes).
5. Project each chunk; envelope as `ChunksPage`.

The `vector_store` instance is the same singleton owned by
`RetrievalService` (avoid building two clients).

---

## 8. Commit plan

Twelve commits, ordered for parallelisable review and minimal
cross-PR conflicts. Each commit ships green.

| # | Commit subject | Files | Effort | Depends on |
|---|---|---|---|---|
| 1 | `refactor(retrieval): lift apply_pipeline_filter to helpers` | `src/pipelines/{rag_query.py,helpers.py}`, `tests/unit/pipelines/test_helpers.py` | 0.5 h | — |
| 2 | `feat(vs): add BaseVectorStore.scroll + cursor helpers` | `src/core/vector_store/{base.py,qdrant.py,chroma.py,cursor.py}`, tests | 2 h | — |
| 3 | `feat(retrieval): SCORE_TYPE class attr on retrievers` | `src/core/retrieval/{base.py,simple.py,hybrid.py}`, tests | 0.25 h | — |
| 4 | `feat(ingest): cancel_token hook (Phase-2 ready, default off)` | `src/models/ingest.py`, `src/pipelines/ingest.py` | 0.5 h | — |
| 5 | `feat(ingest): per-stage timeout wrapper run_ingest_with_timeouts` | `src/pipelines/ingest_runner.py` (new), tests | 1.5 h | 4 |
| 6 | `feat(api): indexing self-check in IngestService via vector_store.scroll` | `src/api/services/ingest.py` (adds `_verify_visible`), `tests/unit/api/test_services_ingest.py` | 0.5 h | 2 |
| 7 | `feat(api): IngestService background runner` | `src/api/services/ingest.py`, tests | 1.5 h | 5, 6, registry (phase1.md step 3) |
| 8 | `feat(api): RetrievalService singleton` | `src/api/services/retrieval.py`, tests | 1 h | 1, 3 |
| 9 | `feat(api): filter expression parser (document_id only)` | `src/api/filters.py`, tests | 0.5 h | — |
| 10 | `feat(api): chunk projection + ChunkMetadata DTO` | `src/api/projections.py`, tests | 0.75 h | — |
| 11 | `feat(api): wire POST /v1/documents + POST /v1/retrievals routes` | `src/api/routes/{documents.py,retrievals.py}`, `src/api/main.py` | 1 h | 7, 8, 9, 10 |
| 12 | `feat(api): GET /v1/documents/{id} + /chunks routes` | `src/api/routes/documents.py` | 0.5 h | 2, 10, 11 |

**Total: ~10.5 h of pipeline/core/service work** (on top of the
~22 h Phase-1 plan budget once `phase1_review.md` and `schema_review.md`
amendments are applied).

### Parallelisable groups

These can land concurrently:

- **Group A (independent):** commits 1, 2, 3, 4, 9, 10
- **Group B (depends on A):** 5 (needs 4), 6 (needs 2), 8 (needs 1+3)
- **Group C (depends on B):** 7 (needs 5+6), 11 (needs 7+8+9+10)
- **Tail:** 12 (needs 11)

With one engineer this is a straight serial walk. With two it
collapses to ~7 h of wall-clock.

---

## 9. Invariants the changes must preserve

Tests guard each — list explicit so they show up in code review.

1. **Tenant isolation invariant.** No retrieval call ever returns a
   chunk from a different tenant. Every test that builds a
   retrieval request asserts this with a positive (right tenant)
   and a negative (wrong tenant) case.

2. **Backwards compatibility for existing pipeline callers.**
   `run_rag_query`, `run_rag_query_batch`, `run_baseline_rag`, and
   the eval pipeline (`src/pipelines/eval_run.py`) all continue to
   work unchanged. The lifted `apply_pipeline_filter` is the only
   surface change; all three existing call sites
   (`rag_query.py:63`, `rag_query.py:119`, `eval_run.py:91`) are
   updated in commit 1 (or covered by a one-cycle backwards-compat
   alias).

3. **No double-pay on the embed model.** `RetrievalService` builds
   the embedding client *once*. A test asserts the embedding model
   instance is the same object across two consecutive calls.

4. **Idempotency of indexing.** A re-run of `run_indexing_pipeline`
   with the same chunks should not duplicate (Qdrant's UUID5 point
   IDs make this true today; existing `_point_id` keeps it true).

5. **`SCORE_TYPE` is stable.** A test pins the exact string values
   so client SDKs that switch on them do not break.

6. **`ChunkMetadata.extra="allow"` does not leak internal fields.**
   `embedding_model`, `tenant_id`, `content_with_weight` MUST be
   absent from any projected chunk. Test asserts via
   `assert "embedding_model" not in projected["metadata"]`.

7. **Cursor opacity.** A test attempts to decode a server-issued
   cursor and confirms a client *cannot* infer pagination state.
   (We allow base64 + JSON because tooling makes it inevitable;
   we do not document the inner shape on the wire.)

---

## 10. Risk register

Real risks worth flagging up front.

### Risk A — Hybrid BM25 corpus build at warmup

`HybridRetriever.warmup()` calls `vector_store.get_all()`
(`src/core/retrieval/hybrid.py:127`). On the first ingest under a
fresh collection, that returns a small corpus. As the corpus grows
(thousands of docs), warmup latency grows linearly.

**Mitigation:** warmup runs once per process — not per request.
Phase 1's single-process model is fine. Phase 2 multi-pod will need
a smarter warmup (only build BM25 for chunks visible under the
caller's tenant, lazily). Track as Phase-2 work; do not solve now.

### Risk B — Qdrant scroll offset stability

Qdrant's scroll offset is implementation-detail; future versions
may change format. Our cursor `v=1` pins a contract; if Qdrant
breaks it, we rev to `v=2`.

**Mitigation:** decoder rejects `v != 1` cleanly. Phase 2 tests pin
the cursor format with a snapshot.

### Risk C — Multi-stage ingest leaves orphan artifacts on failure

A `parsing` failure leaves files under `data/api/runs/{doc_id}/parsed/`
forever. Disk creep.

**Mitigation:** add a step to `IngestService` that on `failed`
status writes a single `failed.txt` marker but leaves the rest for
debugging. Phase-2 reconciliation cron can then sweep `failed`
docs older than N days.

### Risk D — Indexing self-check (§ 4.3) false-positive on race

If `verify_visible` runs before Qdrant's WAL flushes, it might miss
chunks that were just written. Qdrant's `upsert(wait=True)` already
addresses this (`src/core/vector_store/qdrant.py:103`), so the race
is closed in the current code.

**Mitigation:** test explicitly that `wait=True` is set; regression
test breaks if someone removes it.

### Risk E — `score_type` semantics drift

Today: `simple → cosine`, `hybrid → rrf_hybrid`. If someone adds a
new retriever (e.g. `mmr`), they must declare `SCORE_TYPE`. Without
it, callers see `"unknown"` and have no way to interpret.

**Mitigation:** registry pattern not worth it; class attribute is
fine. Linter rule: a CI check that walks `BaseRetriever` subclasses
and refuses `SCORE_TYPE == "unknown"`.

---

## 11. Out of scope (explicit non-changes)

We are deliberately **not** changing:

- `BaseChunker` and any chunker implementation. The chunkers are
  already the right shape; the API just consumes their output.
- `BaseEmbedding`, `BaseGenerator`, `BaseReranker`. No shape changes.
- `EnrichmentConfig` and the enrichment pipeline. No new enrichers,
  no changes to existing ones.
- `Settings` (env-backed). No new fields needed for the two endpoints
  beyond what `ApiSettings` covers.
- Eval pipelines (`src/pipelines/eval_*`). Not touched.
- The CLI (`src/cli.py`). The HTTP API is additive; CLI commands
  unchanged.

If anyone proposes a chunker / retriever / embedder / reranker
change "while we're in there", reject — different PR, different
review.

---

## 12. Acceptance gates

For the pipeline/core changes specifically:

- [ ] `make lint` passes.
- [ ] `make unit-test` passes including:
  - new `tests/unit/pipelines/test_helpers.py::test_apply_pipeline_filter`
  - new `tests/unit/vector_store/test_*_scroll.py`
  - new `tests/unit/vector_store/test_cursor.py`
  - new `tests/unit/retrieval/test_score_type.py`
  - new `tests/unit/api/test_services_*.py`
  - new `tests/unit/api/test_filters.py`
  - new `tests/unit/api/test_projections.py`
- [ ] `tests/unit/pipelines/` existing tests pass unchanged (no
      regressions in `run_rag_query` / `run_rag_query_batch` /
      `run_ingest_pipeline`).
- [ ] `make check` passes.
- [ ] Live smoke: `uv run rag-cli ingest --config configs/rag-ir-mvp3.yml`
      still ingests end-to-end (the pipeline change should be
      invisible to existing CLI users).
- [ ] Live API: upload-poll-retrieve example from `apis_design.md`
      § 9.1 succeeds end-to-end against a real Qdrant.

---

## 13. What lands when

Suggested merge order:

1. **Day 1.** Land Group A (commits 1, 2, 3, 4, 9, 10). Six small
   PRs, mostly mechanical, low review burden.
2. **Day 2 morning.** Land Group B (5, 6, 8). Each depends on Group
   A. Heavier review.
3. **Day 2 afternoon.** Land 7 (IngestService). Most risk.
4. **Day 3 morning.** Land 11 (route wiring). End-to-end test
   becomes possible.
5. **Day 3 afternoon.** Land 12 (read-only endpoints).

End of day 3: the four endpoints work end-to-end. Smoke test
green. PR review took roughly equal effort to writing the code,
which is the right ratio for code at this trust level.
