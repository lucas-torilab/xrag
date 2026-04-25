from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

from src.config.models import (
    AppConfig,
    PipelineConfig,
    ProviderConfig,
    RetrievalConfig,
    SourceConfig,
)
from src.pipelines.helpers import (
    resolve_output_dir,
    resolve_retrieve_top_k,
    run_retrieval,
)


def _app_config(tmp_path: Path) -> AppConfig:
    """Create a minimal config for pipeline helper tests."""
    source_file = tmp_path / "sample.docx"
    source_file.write_text("sample")
    return AppConfig(
        pipeline=PipelineConfig(
            name="baseline",
            mode="parser_only",
            artifact_dir=tmp_path / "artifacts",
        ),
        sources=[SourceConfig(path=source_file, doc_id="doc-1")],
        parser=ProviderConfig(provider="unstructured", options={}),
        artifact_store=ProviderConfig(provider="local_fs", options={}),
    )


def test_resolve_output_dir_uses_override(tmp_path: Path) -> None:
    """Prefer an explicit output directory override."""
    config = _app_config(tmp_path)
    override_dir = tmp_path / "custom-output"

    run_id, resolved_dir = resolve_output_dir(config, override_dir)

    assert run_id == "custom-output"
    assert resolved_dir == override_dir
    assert resolved_dir.exists()


def test_resolve_output_dir_creates_generated_run_dir(tmp_path: Path) -> None:
    """Create a generated run directory when no override is provided."""
    config = _app_config(tmp_path)

    run_id, resolved_dir = resolve_output_dir(config, None)

    assert run_id.startswith("baseline_")
    assert resolved_dir.exists()
    assert resolved_dir.parent == config.pipeline.artifact_dir


# ---------------------------------------------------------------------------
# resolve_retrieve_top_k
# ---------------------------------------------------------------------------


def test_resolve_top_k_without_reranker_returns_base() -> None:
    """No reranker: retrieve and final top_k are both options.top_k."""
    cfg = RetrievalConfig(provider="hybrid", options={"top_k": 7})
    assert resolve_retrieve_top_k(cfg) == (7, 7)


def test_resolve_top_k_with_reranker_defaults() -> None:
    """Reranker present but no rerank options: retrieve=30, final=options.top_k."""
    cfg = RetrievalConfig(
        provider="hybrid",
        options={"top_k": 5},
        reranker=ProviderConfig(provider="cohere", options={}),
    )
    assert resolve_retrieve_top_k(cfg) == (30, 5)


def test_resolve_top_k_with_explicit_rerank_overrides() -> None:
    """Rerank options override both candidates count and final top_k."""
    cfg = RetrievalConfig(
        provider="hybrid",
        options={"top_k": 5},
        reranker=ProviderConfig(
            provider="cohere", options={"candidates": 50, "top_k": 8}
        ),
    )
    assert resolve_retrieve_top_k(cfg) == (50, 8)


# ---------------------------------------------------------------------------
# run_retrieval
# ---------------------------------------------------------------------------


def test_run_retrieval_without_reranker_passes_options_through() -> None:
    """Without a reranker, retriever is called with the user's options verbatim."""
    cfg = RetrievalConfig(provider="hybrid", options={"top_k": 3, "rrf_k": 60})
    retriever = MagicMock()
    retriever.retrieve.return_value = [{"chunk_id": "a"}]

    out = run_retrieval(retriever, None, "q", cfg)

    retriever.retrieve.assert_called_once_with("q", {"top_k": 3, "rrf_k": 60})
    assert out == [{"chunk_id": "a"}]


def test_run_retrieval_with_reranker_bumps_retriever_top_k() -> None:
    """Reranker present: retriever gets candidates count, reranker gets final top_k."""
    cfg = RetrievalConfig(
        provider="hybrid",
        options={"top_k": 5},
        reranker=ProviderConfig(
            provider="cohere", options={"candidates": 30, "top_k": 5}
        ),
    )
    retriever = MagicMock()
    retriever.retrieve.return_value = [{"chunk_id": f"c{i}"} for i in range(30)]
    reranker = MagicMock()
    reranker.rerank.return_value = [{"chunk_id": "best"}]

    out = run_retrieval(retriever, reranker, "q", cfg)

    retrieve_kwargs = retriever.retrieve.call_args[0]
    assert retrieve_kwargs[1]["top_k"] == 30
    rerank_kwargs = reranker.rerank.call_args[0]
    assert rerank_kwargs[2] == {"top_k": 5}
    assert out == [{"chunk_id": "best"}]


def test_effective_reranker_returns_none_when_disabled() -> None:
    """RetrievalConfig.effective_reranker hides a disabled reranker block."""
    cfg = RetrievalConfig(
        provider="hybrid",
        options={"top_k": 5},
        reranker=ProviderConfig(provider="cohere", options={}, enable=False),
    )
    assert cfg.effective_reranker is None


def test_effective_reranker_returns_config_when_enabled() -> None:
    """Default enable=True keeps the reranker block visible."""
    rr = ProviderConfig(provider="cohere", options={"top_k": 5})
    cfg = RetrievalConfig(provider="hybrid", options={"top_k": 5}, reranker=rr)
    assert cfg.effective_reranker is rr


def test_resolve_retrieve_top_k_ignores_disabled_reranker() -> None:
    """A reranker block with enable=False must not influence retrieve/final top_k."""
    cfg = RetrievalConfig(
        provider="hybrid",
        options={"top_k": 7},
        reranker=ProviderConfig(
            provider="cohere",
            options={"candidates": 30, "top_k": 5},
            enable=False,
        ),
    )
    retrieve_top_k, final_top_k = resolve_retrieve_top_k(cfg)
    assert retrieve_top_k == 7
    assert final_top_k == 7


def test_run_retrieval_skips_rerank_when_disabled() -> None:
    """run_retrieval does not call the reranker when enable=False, even if one is built."""
    cfg = RetrievalConfig(
        provider="hybrid",
        options={"top_k": 3},
        reranker=ProviderConfig(
            provider="cohere",
            options={"candidates": 30, "top_k": 3},
            enable=False,
        ),
    )
    retriever = MagicMock()
    retriever.retrieve.return_value = [{"chunk_id": "a"}, {"chunk_id": "b"}]
    reranker = MagicMock()

    out = run_retrieval(retriever, reranker=None, query="q", retrieval_config=cfg)

    assert retriever.retrieve.call_args[0][1]["top_k"] == 3
    reranker.rerank.assert_not_called()
    assert out == [{"chunk_id": "a"}, {"chunk_id": "b"}]


def test_run_retrieval_is_transparent_when_tracing_disabled() -> None:
    """@traceable is a no-op when LANGSMITH_TRACING is unset; results flow through unchanged."""
    import os

    prior = os.environ.pop("LANGSMITH_TRACING", None)
    try:
        cfg = RetrievalConfig(provider="hybrid", options={"top_k": 2})
        retriever = MagicMock()
        retriever.retrieve.return_value = [{"chunk_id": "x"}, {"chunk_id": "y"}]

        out = run_retrieval(retriever, None, "q", cfg)

        assert out == [{"chunk_id": "x"}, {"chunk_id": "y"}]
        retriever.retrieve.assert_called_once()
    finally:
        if prior is not None:
            os.environ["LANGSMITH_TRACING"] = prior


def test_run_retrieval_accepts_langsmith_extra_kwarg() -> None:
    """The @traceable wrapper must not reject langsmith_extra passed through."""
    cfg = RetrievalConfig(provider="hybrid", options={"top_k": 1})
    retriever = MagicMock()
    retriever.retrieve.return_value = [{"chunk_id": "z"}]

    out = run_retrieval(
        retriever,
        None,
        "q",
        cfg,
        langsmith_extra={"tags": ["unit-test"], "metadata": {"probe": True}},
    )

    assert out == [{"chunk_id": "z"}]
