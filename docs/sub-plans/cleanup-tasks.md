# Cleanup Tasks — open work tracker

Single source of truth for **open** work items derived from the cleanup
plans. Completed items are tracked via git history and PR references —
this file is not an archive. When a task ships, **delete it from this
file** and reference the merge commit in the PR description.

Sources:
- [`library-cleanup-plan.md`](library-cleanup-plan.md)
- [`xrag-client-cleanup-plan.md`](xrag-client-cleanup-plan.md)

Backlog items with explicit promotion triggers (separate lifecycle) live
in [`indexing-backlog.md`](indexing-backlog.md) — do not duplicate them
here.

## Conventions

- **Status**: `open` (not started) | `in_progress` (actively worked) |
  `blocked` (waiting on a listed dependency) | `wontfix` (rejected with
  rationale).
- **Priority**: `P0` (defect / release blocker) | `P1` (significant
  debt) | `P2` (polish).
- **Effort**: rough size — `1h`, `0.5d`, `1d`, `2d`. Wall-clock for one
  engineer pair-thinking with this codebase.
- **ID**: stable across edits. Prefix maps to scope:
  `LIB-NN` library/CLI/pipelines, `SDK-NN` xrag/client SDK,
  `INT-NN` integration tests.

When **picking up a task**: change Status to `in_progress`, add a
`Working` line with date + branch, and stop work elsewhere on the task
until it ships or you set Status back to `open`.

When **closing a task**: delete the entry. Put the merge commit hash
in the closing PR's description; that's the audit trail.

---

## Index

| ID | Title | Pri | Status | Effort | Blocks |
|---|---|---|---|---|---|
| [SDK-05](#sdk-05--lock-_get_qdrant_client) | Lock `_get_qdrant_client` against concurrent first-call | P2 | open | 0.5h | — |
| [LIB-07](#lib-07--simpleretriever-warmup-error-logging) | `SimpleRetriever.warmup` error logging | P2 | open | 0.5h | — |
| [LIB-08](#lib-08--yaml-provider-name-validation) | YAML provider-name validation in config loader | P2 | open | 0.5d | — |
| [SDK-06](#sdk-06--type-based-error-classification) | Type-based error classification (drop string heuristics) | P2 | open | 1d | — |

---

## SDK-05 — Lock `_get_qdrant_client`

**Status:** open · **Priority:** P2 · **Effort:** 0.5h · **Source:** xrag-client-cleanup-plan.md #5

**Files**
- `xrag/client/xrag.py:267+` (`_get_qdrant_client`)

**Why**
Two concurrent first calls to `_get_qdrant_client` can each construct a
`QdrantClient(path=...)` against the same on-disk path. The qdrant-client
local mode acquires an OS-level file lock; the second opener raises
loudly ("Storage folder is already in use" or similar). Real bug, but
narrow: the race window only exists on the *very first* call per
`(mode, path/url)` key, and only triggers on path-mode (URL-mode is
HTTP and tolerates duplicate clients). Failure mode is "one of two
concurrent first ingests crashes; the other succeeds and warms the
cache for everyone after." Demoted from P1 to P2 — not a release
blocker, but worth fixing alongside other small SDK polish.

**Approach: simple lock around the whole getter** (matches
`functools.lru_cache` and `sqlalchemy.QueuePool`). DCL was considered
and rejected — empirical survey of popular Python libs (cpython,
openai-python, sqlalchemy, pymongo, redis-py) found zero examples of
DCL for this pattern; everyone uses either eager init or simple lock.
DCL is a Java-era idiom that doesn't pay back in Python where the GIL
makes uncontested locks sub-microsecond.

**Acceptance criteria**
- [ ] `_get_qdrant_client` body wrapped in `self._qdrant_client_lock`
  (`threading.Lock`, init in `__init__`).
- [ ] Single check inside the lock — no DCL acrobatics.
- [ ] Unit test spawns N threads calling `_get_qdrant_client` and
  asserts (a) same instance returned, (b) underlying `QdrantClient`
  factory called exactly once.
- [ ] `make lint` and `make unit-test` green.

**TDD steps**
1. Write `tests/unit/test_client_qdrant_lock.py::test_get_qdrant_client_built_once_under_concurrent_first_call`.
   Mock `QdrantClient` with a `side_effect` that sleeps ~50ms inside the
   constructor — this widens the race window deterministically. Spawn
   8 threads via `ThreadPoolExecutor`, all calling
   `client._get_qdrant_client()`. Assert `MockClient.call_count == 1`
   and all 8 results are `is`-identical.
2. Run — fails on current code (without a lock, the slow constructor
   guarantees multiple threads pass the cache-miss check).
3. Add the lock; wrap the cache-check + build in `with self._qdrant_client_lock:`.
4. Re-run; passes.

---

## LIB-07 — `SimpleRetriever.warmup` error logging

**Status:** open · **Priority:** P2 · **Effort:** 0.5h · **Source:** library-cleanup-plan.md #7

**Files**
- `xrag/core/retrieval/simple.py:25-30`

**Why**
`except Exception: pass` swallows warmup failures silently. If embedding
auth or Qdrant connectivity is broken, the user sees normal cold-start
latency on first query and assumes warmup did its job.

**Acceptance criteria**
- [ ] Log warmup failures at `logging.WARNING` with the exception class
  name + message. Don't re-raise (current best-effort semantics
  preserved).
- [ ] Unit test: monkeypatch `embed_query` to raise, call `warmup()`,
  assert a WARNING record was emitted (use `caplog`).

**TDD steps**
1. Write the caplog test — fails today (current code emits nothing).
2. Add `logger.warning(...)` to the except block.
3. Verify test passes.

---

## LIB-08 — YAML provider-name validation

**Status:** open · **Priority:** P2 · **Effort:** 0.5d · **Source:** library-cleanup-plan.md #8

**Files**
- `xrag/config/loader.py` (post-load step)
- `xrag/config/validator.py` (extend the validator dispatcher with a
  shared `_check_provider_names` helper)

**Why**
`config.chunker.provider = "section_tabel"` (typo) loads cleanly through
Pydantic and only fails 20 minutes into a parse run when the factory
tries to resolve it. The validator dispatcher just shipped (LIB-03)
provides the seam — extend it.

**Acceptance criteria**
- [ ] `_check_provider_names(config)` interrogates each provider
  factory (`build_parser`, `build_chunker`, `build_embedding`, etc.)
  for its registered names and raises `ValueError` listing valid names
  if a typo is found.
- [ ] Wired into `_validate_rag` and `_validate_parser` (and any
  future per-command validators).
- [ ] No I/O — purely registry introspection. <50ms typical.
- [ ] Unit tests cover at least: parser typo, chunker typo, embedding
  typo, valid config no-op.

**TDD steps**
1. Write a test calling `validate_config(cfg_with_typo, "query")` and
   asserting the error message names the bad provider + lists valid
   ones.
2. Confirm fails.
3. Implement `_check_provider_names`.
4. Wire into the dispatcher.

---

## SDK-06 — Type-based error classification

**Status:** open · **Priority:** P2 · **Effort:** 1d · **Source:** xrag-client-cleanup-plan.md #6 · **Downgraded** P1→P2 2026-04-30 (real but rare; pinned dep versions mitigate)

**Files**
- `xrag/client/resources/retrievals.py` (search error path)
- `xrag/client/resources/documents.py` (ingest, list_chunks, delete
  error paths)

**Why**
The "translate to `XragCollectionNotFound`" logic relies on string
matching against the underlying error message. A minor Qdrant or
LangChain release that rewords the error silently demotes typed
exceptions to generic `XragError`, breaking caller `except`
clauses.

**Acceptance criteria**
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

**TDD steps**
1. Catalog all typed mappings used today (one per `except Exception`
   block). Build a matrix of "what underlying exception →
   what xrag exception".
2. For each, write a unit test that injects the underlying exception
   via mock and asserts the right xrag exception comes out.
3. Confirm tests fail (today's string-matching path may or may not
   match the new exception text).
4. Refactor.

---

## See also

- [`indexing-backlog.md`](indexing-backlog.md) — backlog items with
  trigger conditions (B10 retrieve-token optimization, B1–B9 indexing
  experiments). Different lifecycle: do not promote without a measured
  trigger firing.
