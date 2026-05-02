# LIB-08 — YAML provider-name validation

> Catch typos like `chunker.provider: "section_tabel"` at config-load
> time, not 20 minutes into a parse run. The validator dispatcher
> shipped in LIB-03 is the seam.

**Source:** `library-cleanup-plan.md #8`
**Status:** open · **Priority:** P2 · **Effort:** 0.5d

---

## Files

- `xrag/config/loader.py` (post-load step)
- `xrag/config/validator.py` (extend the validator dispatcher with a
  shared `_check_provider_names` helper)

## Why

`config.chunker.provider = "section_tabel"` (typo) loads cleanly through
Pydantic and only fails 20 minutes into a parse run when the factory
tries to resolve it. The validator dispatcher just shipped (LIB-03)
provides the seam — extend it.

## Acceptance criteria

- [ ] `_check_provider_names(config)` interrogates each provider
  factory (`build_parser`, `build_chunker`, `build_embedding`, etc.)
  for its registered names and raises `ValueError` listing valid names
  if a typo is found.
- [ ] Wired into `_validate_rag` and `_validate_parser` (and any
  future per-command validators).
- [ ] No I/O — purely registry introspection. <50ms typical.
- [ ] Unit tests cover at least: parser typo, chunker typo, embedding
  typo, valid config no-op.

## TDD steps

1. Write a test calling `validate_config(cfg_with_typo, "query")`
   and asserting the error message names the bad provider + lists
   valid ones.
2. Confirm fails.
3. Implement `_check_provider_names`.
4. Wire into the dispatcher.
