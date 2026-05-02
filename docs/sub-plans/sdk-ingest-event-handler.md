# SDK-07 — Expose ingest progress events on `documents.ingest()`

> Land a public `on_event=` parameter on the SDK ingest method so consumers
> can render real progress, attach tracing/metrics, and stream events to a
> UI — without re-implementing event dispatch in every consumer.

**GitHub issue:** [#4](https://github.com/henryle97/xrag/issues/4)
**Status:** open · **Priority:** medium · **Effort:** 1d

---

## Why

The pipeline already emits typed `IngestEvent`s through
`xrag/pipelines/ingest.py:311-326`. The SDK method
`DocumentsResource.ingest()` (`xrag/client/resources/documents.py:145-157`)
does **not** expose this — consumers cannot observe stages, render a
real progress bar, or attribute slow ingest time to a specific stage.
Every consumer either flies blind or re-implements observability
outside the library, defeating the point of `xrag` shipping the
events at all.

Issue #4's example uses an **async** callback, the SDK is async-first,
and realistic consumers (FastAPI, Celery+Redis, OpenTelemetry) want
stateful, type-safe per-event handlers. The simplest "sync callable"
solution is hostile to all of these.

---

## Options considered

Three plans were weighed. Option 3 is chosen.

| | Option 1 — sync callable | Option 2 — accept-either callable | **Option 3 — handler class + adapter** |
|---|---|---|---|
| **LOC** | ~30 | ~80 | **~150** |
| **Tests** | 1 | 3 | **4–5** |
| **Type signature** | 1 callable param | 1 union-callable param | **1 param accepting handler / list / callable** |
| **Sync consumer (test, script)** | trivial | trivial | **trivial (via adapter)** |
| **Async consumer (FastAPI, Celery)** | broken (silent footgun) | works | **works** |
| **Stateful observer (counter, queue)** | closures / globals | closures / globals | **natural (subclass holds state)** |
| **Per-event type safety** | weak (`isinstance` dance) | weak | **strong (typed method per event)** |
| **Forward-compat (e.g. add `StageFailed`)** | breaks exhaustive consumers | breaks exhaustive consumers | **clean (default no-op method)** |
| **Drain semantics** | n/a | tracked futures + gather | **tracked futures + gather** |
| **Exception isolation** | propagates (kills ingest) | catch + WARN | **catch + WARN** |
| **RAG-ecosystem convention match** | ❌ | partial | **✅ (LangChain / LlamaIndex / OpenAI all use this shape)** |

### Option 1 — sync-only callable (rejected)

`on_event: Callable[[IngestEvent], None] | None`. The cheapest plan.

**Cons:**
- **Async footgun.** Issue #4's example uses `async def on_event(...)`. Passed to a sync param, the coroutine is silently never awaited — surfaces only as `RuntimeWarning` at GC time.
- **Blocks the pipeline thread.** The pipeline runs in `asyncio.to_thread`; a sync callback that does any I/O (webhook, Redis write) freezes the next stage until it returns.
- **Callback exceptions abort the ingest.** Current `_emit` has no try/except — a buggy observer kills the operation it observes.

**Why rejected:** the LOC saving doesn't justify a public API that misbehaves under the issue author's own example.

### Option 2 — accept-either callable with drain (rejected)

`on_event: Callable[[IngestEvent], None | Awaitable[None]] | None`. Detects sync-vs-async via `inspect.iscoroutinefunction`; bridges async callbacks to the SDK event loop via `asyncio.run_coroutine_threadsafe`; drains pending callbacks before returning the `Document`; catches callback exceptions at the SDK boundary.

Fixes every con of option 1.

**Cons:**
- **Weak per-event type safety.** Consumer writes `if isinstance(ev, ProgressTick): ... elif isinstance(ev, StageStarted): ...` inside one big function. No IDE help on event-specific fields.
- **Stateful observers awkward.** Counters / queues / connections live in closures or globals.
- **Forward-compat hostile.** Adding `StageFailed` later silently breaks consumers using exhaustive `match` / `isinstance` dispatch — they don't know to handle the new variant.
- **Doesn't match RAG-ecosystem convention.** LangChain (`BaseCallbackHandler` + `aon_*`), LlamaIndex (`BaseCallbackHandler`), OpenAI (`AssistantEventHandler`) all converged on handler classes after years of production iteration. Option 2 walks away from that convergence.

**Why rejected:** structurally inferior to option 3 despite being simpler — the deltas (per-event safety, stateful ergonomics, forward-compat) are cheap to buy and expensive to retrofit.

### Option 3 — handler class + callable adapter (chosen)

`IngestEventHandler` ABC with one method per event variant; `CallableEventHandler` adapter so the trivial case stays a one-liner; everything from option 2 (drain, exception isolation, sync-or-async per-method); accept `list[handler]` for fan-out.

See **Solution** below for the full detail.

---

## Files touched

- `xrag/client/resources/documents.py:145-275` — add `on_event=` to
  `ingest()` signature; thread into `IngestRequest(...)` at line 222;
  detect callable vs handler instance vs list; bridge sync/async
  dispatch and drain.
- `xrag/models/ingest.py:27-94` — extend `StageStarted`,
  `StageCompleted`, `ProgressTick` with optional `document_id: str | None`
  to enable multi-document handler correlation.
- `xrag/__init__.py` — export `IngestEventHandler` and
  `CallableEventHandler` alongside the already-exported `IngestEvent`.
- New: `xrag/client/events.py` — `IngestEventHandler` ABC,
  `CallableEventHandler` adapter, `_CompositeHandler` and
  `_SDKDispatcher` internals.
- New: `tests/unit/client/test_documents_ingest_events.py`.

---

## Solution

### Public surface

```python
from xrag import IngestEventHandler

class MyHandler(IngestEventHandler):
    def on_stage_started(self, ev) -> None: ...
    def on_stage_completed(self, ev) -> None: ...
    def on_progress_tick(self, ev) -> None: ...
    def on_source_started(self, ev) -> None: ...
    def on_source_completed(self, ev) -> None: ...
    def on_source_failed(self, ev) -> None: ...
    # All methods may be sync OR async; the SDK detects per-method.

await client.documents.ingest(
    source, collection="docs",
    on_event=MyHandler() | callable_fn | [handler_a, handler_b],
)
```

### Behaviour contract

1. **Sync methods** — invoked directly from the pipeline thread.
2. **Async methods** — scheduled via
   `asyncio.run_coroutine_threadsafe(coro, loop)` from the pipeline
   thread back onto the SDK's running event loop.
3. **Drain semantics** — before `documents.ingest()` returns the
   `Document`, the SDK awaits all tracked async-callback futures via
   `asyncio.gather(..., return_exceptions=True)`. Async callbacks
   complete before the user's `await ingest()` resolves.
4. **Exception isolation** — any callback exception (sync or async) is
   caught at the SDK boundary, logged at WARN with the event type
   and stage. The ingest is unaffected. A buggy observer cannot kill
   an ingest.
5. **Forward-compat** — adding a new event variant (e.g.
   `StageFailed`) means a new method on `IngestEventHandler` with a
   default no-op `pass`. Existing handlers remain valid.

### Multi-handler support

`on_event` accepts `IngestEventHandler | list[IngestEventHandler] |
Callable[[IngestEvent], None | Awaitable[None]] | None`. A list is
internally wrapped in a `_CompositeHandler` that fans events out in
order; a single callable is wrapped in `CallableEventHandler`.

### Multi-document correlation

`StageStarted`, `StageCompleted`, and `ProgressTick` gain an optional
`document_id: str | None` field. When the SDK invokes `run_ingest`
with a single source (the only path used by `documents.ingest()`
today), `document_id` is set. Future multi-source paths set it per
event.

### Production prior art

LangChain `BaseCallbackHandler` + `aon_*` methods, LlamaIndex
`BaseCallbackHandler`, OpenAI `AssistantEventHandler`. All three
independently arrived at handler classes after years of production
iteration. The convergence is unusually strong signal — and the
`asyncio.run_coroutine_threadsafe` thread→loop bridge is the
canonical primitive for sync-producer / async-consumer scenarios.

---

## TDD checkpoints

Write each test as a failing test first, then implement.

1. **`test_ingest_emits_stage_events_in_order_sync_callback`** — pass
   a list-appending callable (`events: list = []; on_event=events.append`),
   run a hermetic ingest with all stages mocked to no-op, assert the
   callback received events in order: `stage_started("parser") →
   stage_completed("parser") → ... → stage_completed("index")`.
2. **`test_ingest_emits_stage_events_in_order_async_callback`** —
   same but with `async def collector(ev): events.append(ev)`. After
   `await ingest(...)` returns, assert all events have flushed (drain
   semantics).
3. **`test_callback_exception_does_not_abort_ingest`** — pass a
   handler whose `on_stage_started` raises `RuntimeError`. Assert the
   ingest still completes successfully and a WARN log was emitted.
4. **`test_list_of_handlers_fans_out_in_order`** — pass
   `[handler_a, handler_b]`. Assert both receive every event.
5. **`test_handler_class_with_unimplemented_methods_does_not_break`** —
   subclass `IngestEventHandler` and only override `on_progress_tick`.
   Assert ingest runs cleanly, the override fires when applicable, and
   no `AttributeError` is raised for un-overridden methods.

**Open question to resolve before TDD:** does `tests/unit/client/`
already have a hermetic ingest fixture (mocking parser + embedding +
vector-store)? If not, the tests need to grow that fixture or the
tests live in `tests/integration/`. Verify during step 1; if no
fixture exists, build a minimal one (mock `run_ingest` to call the
callback directly with a scripted event sequence) so the tests
remain hermetic.

---

## Acceptance criteria

- [ ] `documents.ingest()` accepts `on_event` of types
  `IngestEventHandler | list[IngestEventHandler] | Callable | None`.
- [ ] `IngestEventHandler` and `CallableEventHandler` exported from
  `xrag.__init__`.
- [ ] Sync and async methods on the handler both work without
  consumer-side bridging code.
- [ ] Drain: `await ingest(...)` resolves only after all callback
  futures have flushed.
- [ ] Callback exceptions never abort the ingest; logged at WARN.
- [ ] `StageStarted` / `StageCompleted` / `ProgressTick` carry
  `document_id` when emitted from the SDK ingest path.
- [ ] Existing callers (no `on_event`) see zero behaviour change.
- [ ] Resource docstring includes two runnable examples (sync +
  async).
- [ ] Five unit tests above all pass.
- [ ] `make lint` and `make unit-test` green.

---

## Out of scope (deferred)

- **`StageFailed` event variant.** The pipeline doesn't emit it for
  parser/chunk/index stages today (only `SourceFailed` for per-doc
  preprocess). File a follow-up issue once #4 lands; the
  handler-class shape supports it cleanly via a new method with a
  default no-op.
- **Cancellation interleaving.** Belongs to issue
  [#5](https://github.com/henryle97/xrag/issues/5) (cancel token).
  Stage boundaries from `IngestEvent` are the natural cooperative-
  cancel points; design for cancellation but don't implement here.
- **Sync SDK surface** (`Client` vs `AsyncClient`). Separate
  decision; the handler design is sync- and async-friendly
  regardless of the call-site shape.
- **Control-flow interceptors** (pause / resume / skip from a
  callback). Wrong pattern; needs a different abstraction. Don't try
  to bolt return values onto `IngestEventHandler.on_*`.

---

## See also

- [`ingest-module-plan.md`](ingest-module-plan.md) — pipeline-layer
  `run_ingest` and `IngestRequest.on_event` (already shipped).
- [`xrag-public-api.md`](xrag-public-api.md) — SDK surface
  conventions.
- Related issues:
  [#5](https://github.com/henryle97/xrag/issues/5) (cancellation),
  [#11](https://github.com/henryle97/xrag/issues/11) (pipeline_signature).
  Independent but pair naturally with #4.
