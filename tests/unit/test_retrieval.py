from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.config.models import ProviderConfig
from src.core.retrieval.factory import build_retriever
from src.core.retrieval.simple import SimpleRetriever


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
