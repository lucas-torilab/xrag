# LIB-07 — `SimpleRetriever.warmup` error logging

> Replace the silent `except Exception: pass` in retriever warmup with a
> `logger.warning(...)` so embedding-auth or Qdrant-connectivity failures
> are visible instead of masquerading as "warmup did its job."

**Source:** `library-cleanup-plan.md #7`
**Status:** open · **Priority:** P2 · **Effort:** 0.5h

---

## Files

- `xrag/core/retrieval/simple.py:25-30`

## Why

`except Exception: pass` swallows warmup failures silently. If embedding
auth or Qdrant connectivity is broken, the user sees normal cold-start
latency on first query and assumes warmup did its job.

## Acceptance criteria

- [ ] Log warmup failures at `logging.WARNING` with the exception
  class name + message. Don't re-raise (current best-effort semantics
  preserved).
- [ ] Unit test: monkeypatch `embed_query` to raise, call `warmup()`,
  assert a WARNING record was emitted (use `caplog`).

## TDD steps

1. Write the caplog test — fails today (current code emits nothing).
2. Add `logger.warning(...)` to the except block.
3. Verify test passes.
