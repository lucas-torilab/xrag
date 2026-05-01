# `xrag/client/` SDK Cleanup Plan

Findings from a focused code review of the public Python SDK at
`xrag/client/`. This is the surface that `llm-agent/`, `external/`, and
backend services import. Wider library issues (CLI bloat, eval error
handling, stale CLAUDE.md) are tracked separately in
[`library-cleanup-plan.md`](library-cleanup-plan.md) — this plan stays
scoped to the SDK.

## What this SDK is

`xrag/client/` is the **public typed SDK surface** for the library. It
is an **in-process async wrapper around the pipelines**, not a network
client; under the hood it constructs `BaseEmbedding` / `BaseVectorStore`
/ `BaseRetriever` from `ProviderConfig` and calls `run_ingest` /
`run_retrieval` / `generator.generate` directly via
`asyncio.to_thread`. Entry point is `Xrag(...)`; resources are
`client.documents` (603 lines, the bulk), `client.retrievals`,
`client.rag`. Tenant binding is via `client.for_tenant(tenant_id)`
returning an `XragTenant` view. Provider strings like
`"openai:gpt-4.1-nano"` parse into `ProviderConfig` and are lazy-built
once per client. There is a process-local document registry
(`_doc_registry: dict[str, Document]`) that is **not** persisted.

The shape is good — async-only, typed Pydantic returns (`Document`,
`Chunk`, `RetrievedChunk`), proper resource namespacing. The defects
below cluster in two areas: **lifecycle / resource handling** and
**honesty about durability**.

---

## Issues, priority-ordered

### P0 — Real defects

#### 1. Timeouts are dead code

`xrag/client/xrag.py:73,74,113,114`
```python
timeout_s: float = 30.0,
ingest_timeout_s: float = 600.0,
...
self._timeout_s = timeout_s
self._ingest_timeout_s = ingest_timeout_s
```
Grep across `xrag/client/` confirms these attributes are **never read
anywhere**. A caller passing `timeout_s=5.0` thinking they have capped
retrieval latency gets the same unbounded behavior as the default. This
is a contract lie — the parameter exists, is documented, and does
nothing.

*Category: correctness / DX.*
*Fix:* wrap each `asyncio.to_thread(...)` in `documents.py`, `rag.py`,
and `retrievals.py` with `asyncio.wait_for(..., timeout=self._client._timeout_s)`
(or `_ingest_timeout_s` for ingest), translating `TimeoutError` to
`XragError(code="timeout")`. Or remove the parameters until they're
real.

> **Out of scope: `external_id` duplicate detection.** Earlier drafts
> of this plan flagged `_check_external_id_conflict` as P0. On
> investigation the duplicate-id concern is owned by the upcoming
> wire-API layer (see `docs/sub-plans/api/phase1.md:165-166` —
> `documents` table with a partial index on `(tenant_id, external_id)`,
> upgraded to `UNIQUE` per `schema_review.md:812`). Once Phase 1 ships,
> the API server is the source of truth for document identity and the
> SDK-side check becomes redundant. Until then, the in-process
> `_doc_registry` walk is good enough for first-party callers
> (`llm-agent/`, examples) and trying to "fix" it in the SDK risks
> wasted work that gets superseded.

#### 2. `export_chunks(output=None)` materializes the entire collection

`xrag/client/resources/documents.py:477-511`
```python
if output is None:
    return await asyncio.to_thread(self._scroll_to_list, vs, filter_dict, include_embeddings)
...
def _scroll_to_list(...):
    chunks: list[Chunk] = []
    while True:
        payloads, offset = vs.scroll(filter=filter_dict, limit=_EXPORT_PAGE_SIZE, offset=offset, with_vectors=include_embeddings)
        for p in payloads:
            chunks.append(payload_to_chunk(...))
        if offset is None:
            break
    return chunks
```
The page-walk is correct, but every chunk lands in one Python list.
With `include_embeddings=True` at ~6 KB / chunk, a 200K-chunk multi-doc
collection is 1.2 GB of Python objects. The `output=Path` path already
streams to file via `_scroll_to_file` — that path should be the only
`output=None` survival route, OR `export_chunks` should return an
`AsyncIterator[Chunk]` for the in-memory case.

*Category: scalability.*
*Fix:* either return `AsyncIterator[Chunk]` when `output=None`, or
refuse with `XragValidationError` once an estimated row count exceeds
a configurable cap (say 10K). The async iterator option is the better
SDK shape — callers that genuinely want a list still get
`[c async for c in client.documents.export_chunks(...)]`.

### P1 — Lifecycle and surface

#### 3. No async context manager

`xrag/client/xrag.py:493-518` — `close()` exists but `__aenter__` /
`__aexit__` don't. Every example in `examples/` shows
`client = Xrag(...); try: ...; finally: client.close()` — boilerplate
the SDK should absorb. Adding `async def __aenter__(self): return self`
and `async def __aexit__(self, *exc): self.close()` is a 4-line patch
with zero downside.

*Category: DX / resource lifecycle.*
*Fix:* add the dunder methods. Update one example to
`async with Xrag(...) as client:` so it propagates.

#### 4. `from_app_config` leaks internal `ProviderConfig` past the string-spec layer

`xrag/client/xrag.py:202-205`
```python
if cfg.parser is not None:
    client._parser_cfg = cfg.parser
if cfg.chunker is not None:
    client._chunker_cfg = cfg.chunker
```
The whole point of the string-spec API
(`embedding="openai:text-embedding-3-small"`) is that the SDK owns the
mapping into `ProviderConfig` and can change it. `from_app_config`
punches a hole in that boundary by accepting a YAML-shaped `AppConfig`
and assigning its raw `ProviderConfig` straight into client state.
Future changes to `ProviderConfig` (e.g., renaming an option) silently
break callers using `from_app_config` while string-spec callers stay
protected.

*Category: maintainability / public-surface bloat.*
*Fix:* either delete `from_app_config` (it's a convenience for
tests/CLI bridging — they can call `Xrag(...)` with kwargs), or rename
to `_from_app_config` and document it as internal.

#### 5. Provider builds aren't locked under concurrency

`xrag/client/xrag.py:232-246` — and the parallel methods for
vector_store / retriever / generator. The comment is honest:
```
# Lazy build-once, reuse-forever. A race produces two builds + one leaked
# instance; correctness is preserved, so no lock.
```
For embedding / generator that's true — leaked instance gets GC'd. But
`_get_qdrant_client` (line 267+) caches by `(mode, url_or_path)` and
concurrent first calls can open two Qdrant clients to the same path,
and `QdrantClient(path=...)` holds an embedded RocksDB lock that does
**not** play well with two openers in the same process.

*Category: scalability / concurrency.*
*Fix:* localize a `threading.Lock` on `_get_qdrant_client` only — leave
the others as-is; the comment's risk model holds for them.

#### 6. Error wrapping over string heuristics

`xrag/client/resources/retrievals.py` and `documents.py` — the pattern
`except Exception as e: raise XragError(f"... failed: {e}", ...) from e`
keeps the chained traceback, but the **classification** that turns
"collection missing" into `XragCollectionNotFound` is done by
string-matching the underlying message. Qdrant changing its error
wording in a minor release silently demotes a typed exception to a
generic one, breaking caller `except` clauses.

*Category: correctness / DX.*
*Fix:* classify on exception **type** from
`qdrant_client.http.exceptions` instead of message strings; fall
through to `XragError` only for genuinely unknown errors.

#### 7. `_materialize_source` doesn't close caller-provided `BinaryIO`

`xrag/client/resources/documents.py:596-603` — when the caller passes
an opened file handle, the method copies its contents to a temp path
and never closes the input. SDK convention is "if you opened it, you
close it" — but the SDK should at least document that, because the
temp-write side-effect creates the impression that the SDK takes
ownership.

*Category: resource lifecycle / DX.*
*Fix:* docstring clarification + either `source.close()` in a finally,
or a sentence saying "caller retains ownership."

### P2 — Polish

#### 8. `options` dicts pass through unvalidated

`xrag/client/resources/rag.py:71`, `retrievals.py:48-60` —
`gen_options = dict(self._client._generation_cfg.options or {})` is
forwarded to `generator.generate(...)` raw. A typo
(`temperture: 0.1`) is silently dropped at the OpenAI layer, not caught
at the SDK boundary. Low-leverage, but a typed `RagOptions` Pydantic at
the SDK seam would catch it.

*Category: type safety / DX.*

#### 9. Test coverage is thin on the public surface

`tests/` has component-level tests for retrievers / embeddings but
minimal coverage of `Xrag` lifecycle, `export_chunks` edge cases, or
the `from_app_config` bridge. For a *public SDK*, the entry-point class
deserves dedicated tests; the orchestration layer is where contract
regressions hurt callers most.

*Category: maintainability.*

---

## Quick wins (each < 30 lines)

1. Add `__aenter__` / `__aexit__` to `Xrag` (issue #3) — 4 lines.
2. Log warmup-style errors from `close()` at WARNING (cousin of #3) —
   3 lines.
3. Either remove `timeout_s` / `ingest_timeout_s` from the constructor
   signature, or wire them in (issue #1) — 10 lines for honest removal,
   30 for the wire-up.

## Strategic refactors

1. **Replace string-error heuristics with type-based classification**
   (issue #6). Audit every `except Exception as e` in the resources
   submodule, switch to typed Qdrant / OpenAI exceptions.
2. **Decide on `from_app_config`** (issue #4). Either privatize it or
   delete it — but stop letting `ProviderConfig` cross the SDK
   boundary.

---

## Before/after — highest-leverage change

### Async context manager (P1 #3)

**Before** — every example does this:
```python
client = Xrag(qdrant_path="./vectors", embedding="openai:text-embedding-3-small", ...)
try:
    doc = await client.documents.ingest(source=Path("a.pdf"), collection="c")
finally:
    client.close()
```

**After** — add to `xrag.py` next to `close()`:
```python
async def __aenter__(self) -> "Xrag":
    return self

async def __aexit__(self, exc_type, exc, tb) -> None:
    self.close()
```
And callers shrink to:
```python
async with Xrag(qdrant_path="./vectors", embedding="...") as client:
    doc = await client.documents.ingest(source=Path("a.pdf"), collection="c")
```
Plus a sync `__enter__` / `__exit__` if anyone uses the client from
sync code.

---

## Verdict

**Production-ready for first-party callers (`llm-agent/`, internal
backend) — not yet ready for external SDK consumers.**

The architecture is right (string-spec providers, async, typed returns,
tenant binding, lazy build). The blockers are honesty issues: a
documented timeout that didn't enforce and an export API that loaded
unbounded data. Neither required redesign — both were 1–2 day fixes.
Items #1–#2 above are the gating ones; ship those plus the
async-context-manager polish before this SDK gets a public version
number. After that, `from_app_config` and the string-error
classification are the remaining sharp edges, both fixable in a single
afternoon. Duplicate-id enforcement is owned by the upcoming wire-API
layer (`docs/sub-plans/api/phase1.md`) and intentionally out of scope
for the SDK.

Compared to the wider library review, this module is in **better**
structural shape than `cli.py` or the eval pipeline — it just needs the
contract lies cleaned up before it's safe to hand to anyone outside the
team.
