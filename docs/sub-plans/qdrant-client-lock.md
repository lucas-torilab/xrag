# SDK-05 — Lock `_get_qdrant_client` against concurrent first-call

> Wrap the cache-check + builder in a `threading.Lock` so two concurrent
> first calls to `_get_qdrant_client` for the same on-disk path do not
> race the qdrant-client local-mode file lock.

**Source:** `xrag-client-cleanup-plan.md #5`
**Status:** open · **Priority:** P2 · **Effort:** 0.5h

---

## Files

- `xrag/client/xrag.py:267+` (`_get_qdrant_client`)

## Why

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

## Approach: simple lock around the whole getter

Matches `functools.lru_cache` and `sqlalchemy.QueuePool`. Double-checked
locking (DCL) was considered and rejected — empirical survey of
popular Python libs (cpython, openai-python, sqlalchemy, pymongo,
redis-py) found zero examples of DCL for this pattern; everyone uses
either eager init or a simple lock. DCL is a Java-era idiom that
doesn't pay back in Python where the GIL makes uncontested locks
sub-microsecond.

## Acceptance criteria

- [ ] `_get_qdrant_client` body wrapped in
  `self._qdrant_client_lock` (`threading.Lock`, init in `__init__`).
- [ ] Single check inside the lock — no DCL acrobatics.
- [ ] Unit test spawns N threads calling `_get_qdrant_client` and
  asserts (a) same instance returned, (b) underlying `QdrantClient`
  factory called exactly once.
- [ ] `make lint` and `make unit-test` green.

## TDD steps

1. Write
   `tests/unit/test_client_qdrant_lock.py::test_get_qdrant_client_built_once_under_concurrent_first_call`.
   Mock `QdrantClient` with a `side_effect` that sleeps ~50ms inside
   the constructor — this widens the race window deterministically.
   Spawn 8 threads via `ThreadPoolExecutor`, all calling
   `client._get_qdrant_client()`. Assert `MockClient.call_count == 1`
   and all 8 results are `is`-identical.
2. Run — fails on current code (without a lock, the slow constructor
   guarantees multiple threads pass the cache-miss check).
3. Add the lock; wrap the cache-check + build in
   `with self._qdrant_client_lock:`.
4. Re-run; passes.
