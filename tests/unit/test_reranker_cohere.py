from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


def _make_reranker(model: str = "rerank-v3.5", strict: bool = False):
    """Build a CohereReranker with a mocked Cohere client."""
    with patch("cohere.Client") as mock_client_cls:
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        from src.core.reranker.cohere import CohereReranker

        reranker = CohereReranker(api_key="test-key", model=model, strict=strict)
    return reranker, mock_client


def _fake_response(order: list[tuple[int, float]]):
    """Build a SimpleNamespace matching the Cohere rerank response shape."""
    return SimpleNamespace(
        results=[SimpleNamespace(index=i, relevance_score=s) for i, s in order]
    )


# ---------------------------------------------------------------------------
# Score mapping + ordering
# ---------------------------------------------------------------------------

def test_rerank_applies_cohere_scores_and_sorts() -> None:
    """Scores from Cohere override input order; chunks are sorted by rerank_score."""
    reranker, client = _make_reranker()
    client.rerank.return_value = _fake_response(
        [(0, 0.1), (1, 0.9), (2, 0.5)]
    )
    chunks = [
        {"chunk_id": "a", "content": "alpha"},
        {"chunk_id": "b", "content": "bravo"},
        {"chunk_id": "c", "content": "charlie"},
    ]
    out = reranker.rerank("q", chunks, {})
    assert [c["chunk_id"] for c in out] == ["b", "c", "a"]
    assert out[0]["rerank_score"] == pytest.approx(0.9)
    assert out[0]["score"] == pytest.approx(0.9)


def test_rerank_preserves_original_chunk_metadata() -> None:
    """Metadata on input chunks survives reranking."""
    reranker, client = _make_reranker()
    client.rerank.return_value = _fake_response([(0, 0.7)])
    chunks = [{"chunk_id": "a", "content": "x", "heading_path": "Intro"}]
    out = reranker.rerank("q", chunks, {})
    assert out[0]["heading_path"] == "Intro"


def test_rerank_top_k_truncates() -> None:
    """top_k option caps the returned chunk count."""
    reranker, client = _make_reranker()
    client.rerank.return_value = _fake_response(
        [(0, 0.3), (1, 0.9), (2, 0.6)]
    )
    chunks = [{"chunk_id": f"c{i}", "content": f"t{i}"} for i in range(3)]
    out = reranker.rerank("q", chunks, {"top_k": 2})
    assert [c["chunk_id"] for c in out] == ["c1", "c2"]


def test_rerank_prefers_content_with_weight() -> None:
    """When chunk has content_with_weight, it is sent to Cohere instead of content."""
    reranker, client = _make_reranker()
    client.rerank.return_value = _fake_response([(0, 0.5)])
    chunks = [
        {
            "chunk_id": "a",
            "content": "raw",
            "content_with_weight": "weighted version",
        }
    ]
    reranker.rerank("q", chunks, {})
    _, kwargs = client.rerank.call_args
    assert kwargs["documents"] == ["weighted version"]


# ---------------------------------------------------------------------------
# Empty input
# ---------------------------------------------------------------------------

def test_rerank_empty_chunks_returns_empty() -> None:
    """No chunks in → no call to Cohere and empty list out."""
    reranker, client = _make_reranker()
    out = reranker.rerank("q", [], {})
    assert out == []
    client.rerank.assert_not_called()


# ---------------------------------------------------------------------------
# API failure: default fallback vs strict raise
# ---------------------------------------------------------------------------

def test_rerank_api_failure_falls_back_to_input_order_by_default() -> None:
    """Non-strict mode: Cohere error → return original chunks truncated to top_k."""
    reranker, client = _make_reranker(strict=False)
    client.rerank.side_effect = RuntimeError("cohere down")
    chunks = [{"chunk_id": f"c{i}", "content": f"t{i}"} for i in range(5)]
    out = reranker.rerank("q", chunks, {"top_k": 3})
    assert [c["chunk_id"] for c in out] == ["c0", "c1", "c2"]


def test_rerank_api_failure_raises_when_strict(caplog) -> None:
    """Strict mode: Cohere error propagates so eval runs fail loudly."""
    reranker, client = _make_reranker(strict=True)
    client.rerank.side_effect = RuntimeError("cohere down")
    chunks = [{"chunk_id": "a", "content": "x"}]
    with pytest.raises(RuntimeError, match="cohere down"):
        reranker.rerank("q", chunks, {})


def test_rerank_api_failure_logs_warning(caplog) -> None:
    """Non-strict fallback logs a warning with the model name."""
    import logging

    reranker, client = _make_reranker(model="rerank-v3.5")
    client.rerank.side_effect = RuntimeError("cohere down")
    with caplog.at_level(logging.WARNING, logger="src.core.reranker.cohere"):
        reranker.rerank("q", [{"chunk_id": "a", "content": "x"}], {})
    assert any("cohere rerank failed" in rec.message for rec in caplog.records)
    assert any("rerank-v3.5" in rec.message for rec in caplog.records)


# ---------------------------------------------------------------------------
# API call shape
# ---------------------------------------------------------------------------

def test_rerank_sends_expected_request_shape() -> None:
    """Client.rerank is called with model, query, documents, top_n, return_documents."""
    reranker, client = _make_reranker(model="rerank-english-v3.0")
    client.rerank.return_value = _fake_response([(0, 0.5)])
    reranker.rerank("hello", [{"chunk_id": "a", "content": "doc1"}], {})
    _, kwargs = client.rerank.call_args
    assert kwargs["model"] == "rerank-english-v3.0"
    assert kwargs["query"] == "hello"
    assert kwargs["documents"] == ["doc1"]
    assert kwargs["top_n"] == 1
    assert kwargs["return_documents"] is False
