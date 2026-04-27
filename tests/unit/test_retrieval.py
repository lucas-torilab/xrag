from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from xrag.config.models import ProviderConfig
from xrag.core.retrieval.factory import build_retriever
from xrag.core.retrieval.simple import SimpleRetriever


def test_build_retriever_raises_on_unsupported_provider() -> None:
    """Reject unknown retrieval provider names."""
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    with pytest.raises(ValueError, match="unsupported retrieval provider"):
        build_retriever(
            ProviderConfig(provider="unknown", options={}),
            mock_embedding,
            mock_vector_store,
        )


def test_build_retriever_simple() -> None:
    """Build simple retriever with injected dependencies."""
    mock_embedding = MagicMock()
    mock_vector_store = MagicMock()
    retriever = build_retriever(
        ProviderConfig(provider="simple", options={}),
        mock_embedding,
        mock_vector_store,
    )
    assert isinstance(retriever, SimpleRetriever)


def test_simple_retriever_embeds_and_queries() -> None:
    """Simple retriever calls embed_query then vector_store.query."""
    mock_embedding = MagicMock()
    mock_embedding.embed_query.return_value = [0.1, 0.2, 0.3]

    mock_vector_store = MagicMock()
    mock_vector_store.query.return_value = [
        {"chunk_id": "c1", "content": "Revenue", "score": 0.95},
        {"chunk_id": "c2", "content": "Expenses", "score": 0.80},
    ]

    retriever = SimpleRetriever(embedding=mock_embedding, vector_store=mock_vector_store)
    results = retriever.retrieve("What is revenue?", {"top_k": 2})

    mock_embedding.embed_query.assert_called_once_with("What is revenue?", {"top_k": 2})
    mock_vector_store.query.assert_called_once_with([0.1, 0.2, 0.3], top_k=2, options={"top_k": 2})
    assert len(results) == 2
    assert results[0]["chunk_id"] == "c1"


def test_simple_retriever_defaults_top_k() -> None:
    """Default top_k is 5 when not specified in options."""
    mock_embedding = MagicMock()
    mock_embedding.embed_query.return_value = [0.1]
    mock_vector_store = MagicMock()
    mock_vector_store.query.return_value = []

    retriever = SimpleRetriever(embedding=mock_embedding, vector_store=mock_vector_store)
    retriever.retrieve("test", {})

    mock_vector_store.query.assert_called_once_with([0.1], top_k=5, options={})


def test_simple_retriever_raises_on_embedding_model_drift() -> None:
    """Mismatch between runtime embedder and indexed ``embedding_model`` fails fast."""
    from xrag.core.retrieval.drift import EmbeddingModelDriftError

    mock_embedding = MagicMock()
    mock_embedding.model_name = "text-embedding-3-large"
    mock_embedding.embed_query.return_value = [0.1, 0.2]

    mock_vector_store = MagicMock()
    mock_vector_store.query.return_value = [
        {"chunk_id": "c1", "content": "x", "embedding_model": "text-embedding-3-small"},
    ]
    retriever = SimpleRetriever(embedding=mock_embedding, vector_store=mock_vector_store)
    with pytest.raises(EmbeddingModelDriftError, match="embedding model drift"):
        retriever.retrieve("q", {})


def test_simple_retriever_passes_when_embedding_model_matches() -> None:
    """Matching ``embedding_model`` passes the drift check."""
    mock_embedding = MagicMock()
    mock_embedding.model_name = "text-embedding-3-small"
    mock_embedding.embed_query.return_value = [0.1, 0.2]

    mock_vector_store = MagicMock()
    mock_vector_store.query.return_value = [
        {"chunk_id": "c1", "content": "x", "embedding_model": "text-embedding-3-small"},
    ]
    retriever = SimpleRetriever(embedding=mock_embedding, vector_store=mock_vector_store)
    out = retriever.retrieve("q", {})
    assert out[0]["chunk_id"] == "c1"


def test_simple_retriever_drift_check_skipped_for_legacy_collection() -> None:
    """Chunks without ``embedding_model`` payload bypass the check (legacy path)."""
    mock_embedding = MagicMock()
    mock_embedding.model_name = "text-embedding-3-large"
    mock_embedding.embed_query.return_value = [0.1, 0.2]

    mock_vector_store = MagicMock()
    mock_vector_store.query.return_value = [{"chunk_id": "c1", "content": "x"}]
    retriever = SimpleRetriever(embedding=mock_embedding, vector_store=mock_vector_store)
    out = retriever.retrieve("q", {})
    assert out[0]["chunk_id"] == "c1"


def test_simple_retriever_drift_check_runs_only_once() -> None:
    """Drift check is one-shot — second call sees a mismatched payload but does not raise."""
    mock_embedding = MagicMock()
    mock_embedding.model_name = "text-embedding-3-small"
    mock_embedding.embed_query.return_value = [0.1, 0.2]

    mock_vector_store = MagicMock()
    mock_vector_store.query.side_effect = [
        [{"chunk_id": "c1", "embedding_model": "text-embedding-3-small"}],
        [{"chunk_id": "c2", "embedding_model": "text-embedding-3-large"}],
    ]
    retriever = SimpleRetriever(embedding=mock_embedding, vector_store=mock_vector_store)
    retriever.retrieve("q1", {})
    # Second call would fail if the check ran again — guards against per-query overhead.
    retriever.retrieve("q2", {})
