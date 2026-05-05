"""Public-API contract test (v0.1.0).

This test is the SemVer gate for the xrag library surface. Every change
to ``xrag/__init__.py``'s public exports must update this test; any
unintentional addition or removal causes a failure.

The end-to-end "ingest + query" smoke test that reproduces the mvp3 dev
run (`experiments/eval/rag-ir-mvp3-all-docs-20260426-1658/`) is
intentionally NOT run here — it requires OPENAI_API_KEY, a running
Qdrant, and ~2 minutes of wall time. It lives in a separate
``tests/integration/`` suite that's gated on env presence.
"""

from __future__ import annotations

EXPECTED_PUBLIC_API: frozenset[str] = frozenset(
    {
        # High-level client (v0.2)
        "Xrag",
        "XragTenant",
        "DocumentsResource",
        "RetrievalsResource",
        "RagResource",
        # Functional API (lazy)
        "run_ingest",
        "run_rag",
        # Config
        "AppConfig",
        "ProviderConfig",
        "RetrievalConfig",
        "SourceConfig",
        "IngestStage",
        "load_config",
        # Ingest request / result / events
        "IngestRequest",
        "IngestResult",
        "IngestEvent",
        "StageStarted",
        "StageCompleted",
        "SourceStarted",
        "SourceCompleted",
        "SourceFailed",
        "SourceError",
        "ProgressTick",
        # Document / Chunk / Retrieval / RAG models (v0.2)
        "Document",
        "DocumentStatus",
        "Chunk",
        "ChunkMetadata",
        "ChunksPage",
        "ChunkValidationError",
        "ValidationReport",
        "validate_chunks",
        "validate_chunks_file",
        "chunks_json_schema",
        "chunks_from_internal_json",
        "ScoredChunk",
        "RetrievalRequest",
        "RetrievalResult",
        "RagRequest",
        "RagResult",
        "TokenUsage",
        "RagQueryResult",
        # Errors (v0.2)
        "XragError",
        "XragValidationError",
        "XragDocumentNotFound",
        "XragCollectionNotFound",
        "XragCollectionDimMismatch",
        "XragDocumentConflict",
        "XragGenerationNotConfigured",
        "XragChunksInvalid",
        "XragArtifactsError",
        "XragTransientError",
        # Version
        "__version__",
    }
)


def test_xrag_module_imports_cleanly() -> None:
    """Importing xrag must succeed without optional extras installed."""
    import xrag  # noqa: F401


def test_version_is_semver() -> None:
    """Version must parse as PEP 440 (covers `0.2.0`, `0.2.0a1`, dev/local segments)."""
    from packaging.version import InvalidVersion, Version

    import xrag

    try:
        v = Version(xrag.__version__)
    except InvalidVersion as e:
        raise AssertionError(f"xrag.__version__={xrag.__version__!r} is not PEP 440") from e
    # release tuple is the (major, minor, patch, ...) prefix
    assert len(v.release) >= 2, f"need at least major.minor in {xrag.__version__!r}"


def test_all_matches_expected_surface() -> None:
    """`xrag.__all__` must equal the documented public-API set exactly.

    Adding or removing a symbol from `__all__` is a SemVer-relevant
    change. Update both `xrag/__init__.py` and EXPECTED_PUBLIC_API in
    this test in the same commit.
    """
    import xrag

    actual = frozenset(xrag.__all__)
    missing = EXPECTED_PUBLIC_API - actual
    extra = actual - EXPECTED_PUBLIC_API
    assert not missing, f"Public API missing expected symbols: {sorted(missing)}"
    assert not extra, f"Public API has unexpected symbols: {sorted(extra)}"


def test_all_exports_are_resolvable() -> None:
    """Every name in `__all__` must be accessible as `xrag.<name>`.

    This catches misspellings, deleted lazy targets, and `__getattr__`
    fallthrough bugs.
    """
    import xrag

    for name in xrag.__all__:
        assert hasattr(xrag, name), f"xrag.{name} is in __all__ but unreachable"


def test_lazy_entry_points_are_callable() -> None:
    """`run_ingest` and `run_rag` are lazy (PEP 562). Verify they
    resolve to callable functions and do not raise on attribute access."""
    import xrag

    assert callable(xrag.run_ingest)
    assert callable(xrag.run_rag)


def test_dir_includes_lazy_attrs() -> None:
    """`dir(xrag)` must surface the lazy entry points so REPL/IDE
    autocompletion finds them."""
    import xrag

    listed = set(dir(xrag))
    assert "run_ingest" in listed
    assert "run_rag" in listed
