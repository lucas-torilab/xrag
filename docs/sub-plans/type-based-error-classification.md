# SDK-06 — Type-based error classification (drop string heuristics)

> Replace string-match classification of underlying provider errors
> with `except` clauses on typed exceptions. A minor Qdrant or
> LangChain release that rewords its error message currently demotes
> typed exceptions to generic `XragError` and breaks caller `except`
> clauses.

**Source:** `xrag-client-cleanup-plan.md #6` ·
**Downgraded:** P1→P2 2026-04-30 (real but rare; pinned dep versions
mitigate)
**Status:** open · **Priority:** P2 · **Effort:** 1d

---

## Files

- `xrag/client/resources/retrievals.py` (search error path)
- `xrag/client/resources/documents.py` (ingest, list_chunks, delete
  error paths)

## Why

The "translate to `XragCollectionNotFound`" logic relies on string
matching against the underlying error message. A minor Qdrant or
LangChain release that rewords the error silently demotes typed
exceptions to generic `XragError`, breaking caller `except` clauses.

## Acceptance criteria

- [ ] Every `except Exception as e: raise XragError(...)` in
  `xrag/client/resources/` audited.
- [ ] Replace string-match classification with `except` clauses on
  typed exceptions from `qdrant_client.http.exceptions` and any
  OpenAI/LangChain exception classes used.
- [ ] Fall through to generic `XragError` only for genuinely unknown
  exception types.
- [ ] Unit tests: for each typed mapping (e.g.
  `qdrant.http.exceptions.UnexpectedResponse(404)` →
  `XragCollectionNotFound`), one test asserting the type-based path
  fires.

## TDD steps

1. Catalog all typed mappings used today (one per `except Exception`
   block). Build a matrix of "what underlying exception → what xrag
   exception".
2. For each, write a unit test that injects the underlying exception
   via mock and asserts the right xrag exception comes out.
3. Confirm tests fail (today's string-matching path may or may not
   match the new exception text).
4. Refactor.
