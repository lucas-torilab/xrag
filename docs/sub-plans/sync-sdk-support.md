# SDK-08 — Sync entry point for `Xrag` client

> Offer a synchronous surface so callers in non-async contexts (notebooks,
> Streamlit, Django sync views, simple scripts) can use the SDK without
> wrapping every call in `asyncio.run(...)`.

**Source:** chat thread 2026-05-02 (sync-vs-async review)
**Status:** open · **Priority:** low · **Effort:** ~0.5d once triggered

---

## Trigger — do NOT pick up speculatively

The SDK is intentionally async-only today (see
[`xrag-client-cleanup-plan.md`](xrag-client-cleanup-plan.md) §"async-only").
That decision still stands. Only promote this task when **at least one**
of the following has actually happened:

1. A real consumer (named project / named user) has hit friction calling
   the async SDK from a sync context and asked for sync support.
2. We add an entry point where `asyncio.run` does not work cleanly
   (e.g. Streamlit, a notebook with an already-running loop, an
   embedded REPL) and the workaround burden falls on multiple callers.
3. A backend integration team asks for sync because their framework
   choice rules out async (rare — most modern Python web frameworks
   speak async natively).

Speculative "we might want this someday" is **not** a trigger. Parallel
sync+async surfaces are 2× the API surface, examples, and tests; the
big SDKs (`httpx`, `openai`) earn that cost via a mixed consumer base
we don't have.

## Files (when triggered)

- `xrag/client/xrag.py` — async `Xrag` stays the source of truth.
- New: `xrag/client/sync.py` — thin `SyncXrag` wrapper.
- New: `xrag/client/resources/_sync.py` — sync mirrors of
  `documents` / `retrievals` / `rag` resources.
- `examples/` — one sync example.
- `tests/unit/test_client_sync.py`.

## Approach: thin wrapper over the async client

Each sync method wraps a single `asyncio.run(self._async.<method>(...))`
call. Pattern:

```python
class SyncXrag:
    def __init__(self, **kwargs) -> None:
        self._async = Xrag(**kwargs)
        self.documents = SyncDocumentsResource(self._async.documents)
        ...

class SyncDocumentsResource:
    def __init__(self, inner: DocumentsResource) -> None:
        self._inner = inner

    def ingest(self, *args, **kwargs) -> Document:
        return asyncio.run(self._inner.ingest(*args, **kwargs))
```

### Patterns invoked

- **Adapter** — `SyncXrag` adapts the async resource interface into a
  sync one without reimplementing logic. Fits because the underlying
  pipeline calls are already sync-bound (the async layer is a thin
  `to_thread` jacket); a sync adapter is the natural inverse.
- **Alternatives rejected:**
  - *Fork resources into sync+async parallel implementations* (the
    `httpx` model). Doubles the API surface and the test matrix —
    not justified for a single-consumer SDK.
  - *Run a private background event loop and `run_coroutine_threadsafe`
    onto it* (the `nest_asyncio` model). Solves the
    "already-in-a-loop" case but adds threading complexity and a hidden
    background thread per client. Defer until trigger #2 actually
    fires.

### Trade-offs

- **Pro:** ~50 lines per resource, fully delegates to the audited async
  path — no logic divergence risk.
- **Con:** `asyncio.run()` cannot be called from within an existing
  event loop. Streamlit/notebook users with a running loop will still
  hit `RuntimeError: asyncio.run() cannot be called from a running
  event loop`. If trigger #2 is the actual driver, the cheap wrapper
  isn't enough — escalate to the background-loop pattern.

## Acceptance criteria

- [ ] `SyncXrag` class with the same construction signature as
  `Xrag` (kwargs constructor + `from_env` + `from_app_config`).
- [ ] Sync mirrors for every public method on `documents`,
  `retrievals`, `rag` resources.
- [ ] Sync `__enter__` / `__exit__` calling `close()`.
- [ ] One example `examples/10_sync_quickstart.py` mirroring
  `01_quickstart.py` without `asyncio.run`.
- [ ] Unit test exercising the `ingest → ask` round-trip via
  `SyncXrag` with mocked providers.
- [ ] `make lint` and `make unit-test` green.

## TDD steps

1. Write `tests/unit/test_client_sync.py::test_sync_ingest_and_ask`
   with mocked embedding + qdrant + generator. Assert the sync calls
   return the same typed objects (`Document`, `RagResult`) as the
   async path.
2. Implement `SyncXrag` + sync resource wrappers; thread the test
   green.
3. Add example; run it manually against a local Qdrant path to
   confirm no `asyncio.run` issues outside the test harness.
