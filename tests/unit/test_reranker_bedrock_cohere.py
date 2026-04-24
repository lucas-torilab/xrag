from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


def _make_reranker(
    model: str = "cohere.rerank-v3-5:0",
    region: str | None = "us-west-2",
    aws_access_key_id: str | None = "AKIA-TEST",
    aws_secret_access_key: str | None = "secret",
    aws_session_token: str | None = None,
    strict: bool = False,
):
    """Build a BedrockCohereReranker with a mocked boto3 client."""
    with patch("boto3.client") as mock_boto3_client:
        mock_client = MagicMock()
        mock_boto3_client.return_value = mock_client
        from src.core.reranker.bedrock_cohere import BedrockCohereReranker

        reranker = BedrockCohereReranker(
            model=model,
            region=region,
            aws_access_key_id=aws_access_key_id,
            aws_secret_access_key=aws_secret_access_key,
            aws_session_token=aws_session_token,
            strict=strict,
        )
    return reranker, mock_client, mock_boto3_client


def _fake_response(order: list[tuple[int, float]]):
    return {"results": [{"index": i, "relevanceScore": s} for i, s in order]}


# ---------------------------------------------------------------------------
# resolve_model_arn
# ---------------------------------------------------------------------------

def test_resolve_model_arn_expands_bare_id() -> None:
    from src.core.reranker.bedrock_cohere import resolve_model_arn

    arn = resolve_model_arn("cohere.rerank-v3-5:0", "us-west-2")
    assert arn == "arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0"


def test_resolve_model_arn_passes_full_arn_through() -> None:
    from src.core.reranker.bedrock_cohere import resolve_model_arn

    full = "arn:aws:bedrock:eu-central-1::foundation-model/cohere.rerank-v3-5:0"
    assert resolve_model_arn(full, "us-west-2") == full


def test_resolve_model_arn_requires_region_for_bare_id() -> None:
    from src.core.reranker.bedrock_cohere import resolve_model_arn

    with pytest.raises(ValueError, match="requires a region"):
        resolve_model_arn("cohere.rerank-v3-5:0", "")


# ---------------------------------------------------------------------------
# Client construction
# ---------------------------------------------------------------------------

def test_client_built_with_explicit_credentials() -> None:
    """Explicit key + secret are passed through to boto3.client."""
    _, _, mock_boto3_client = _make_reranker()
    _, kwargs = mock_boto3_client.call_args
    assert kwargs["service_name"] == "bedrock-agent-runtime"
    assert kwargs["region_name"] == "us-west-2"
    assert kwargs["aws_access_key_id"] == "AKIA-TEST"
    assert kwargs["aws_secret_access_key"] == "secret"
    assert "aws_session_token" not in kwargs


def test_client_includes_session_token_when_provided() -> None:
    """STS session token is forwarded when supplied."""
    _, _, mock_boto3_client = _make_reranker(aws_session_token="token-123")
    _, kwargs = mock_boto3_client.call_args
    assert kwargs["aws_session_token"] == "token-123"


def test_client_omits_credentials_when_unset() -> None:
    """When no explicit keys are passed, boto3 default credential chain is used."""
    _, _, mock_boto3_client = _make_reranker(
        aws_access_key_id=None, aws_secret_access_key=None
    )
    _, kwargs = mock_boto3_client.call_args
    assert "aws_access_key_id" not in kwargs
    assert "aws_secret_access_key" not in kwargs


# ---------------------------------------------------------------------------
# Request shape
# ---------------------------------------------------------------------------

def test_rerank_sends_expected_request_shape() -> None:
    """queries/sources/rerankingConfiguration match the Bedrock rerank API."""
    reranker, client, _ = _make_reranker()
    client.rerank.return_value = _fake_response([(0, 0.7)])
    reranker.rerank("hello", [{"chunk_id": "a", "content": "doc"}], {})
    _, kwargs = client.rerank.call_args
    assert kwargs["queries"] == [{"type": "TEXT", "textQuery": {"text": "hello"}}]
    assert kwargs["sources"] == [
        {
            "type": "INLINE",
            "inlineDocumentSource": {
                "type": "TEXT",
                "textDocument": {"text": "doc"},
            },
        }
    ]
    rrc = kwargs["rerankingConfiguration"]
    assert rrc["type"] == "BEDROCK_RERANKING_MODEL"
    assert rrc["bedrockRerankingConfiguration"]["modelConfiguration"]["modelArn"] == (
        "arn:aws:bedrock:us-west-2::foundation-model/cohere.rerank-v3-5:0"
    )
    assert rrc["bedrockRerankingConfiguration"]["numberOfResults"] == 1


def test_rerank_prefers_content_with_weight() -> None:
    reranker, client, _ = _make_reranker()
    client.rerank.return_value = _fake_response([(0, 0.5)])
    chunks = [{"chunk_id": "a", "content": "raw", "content_with_weight": "weighted"}]
    reranker.rerank("q", chunks, {})
    _, kwargs = client.rerank.call_args
    assert kwargs["sources"][0]["inlineDocumentSource"]["textDocument"]["text"] == (
        "weighted"
    )


# ---------------------------------------------------------------------------
# Score mapping + ordering
# ---------------------------------------------------------------------------

def test_rerank_applies_scores_and_sorts() -> None:
    reranker, client, _ = _make_reranker()
    client.rerank.return_value = _fake_response([(0, 0.1), (1, 0.9), (2, 0.5)])
    chunks = [
        {"chunk_id": "a", "content": "alpha"},
        {"chunk_id": "b", "content": "bravo"},
        {"chunk_id": "c", "content": "charlie"},
    ]
    out = reranker.rerank("q", chunks, {})
    assert [c["chunk_id"] for c in out] == ["b", "c", "a"]
    assert out[0]["rerank_score"] == pytest.approx(0.9)
    assert out[0]["score"] == pytest.approx(0.9)


def test_rerank_top_k_truncates() -> None:
    reranker, client, _ = _make_reranker()
    client.rerank.return_value = _fake_response([(0, 0.3), (1, 0.9), (2, 0.6)])
    chunks = [{"chunk_id": f"c{i}", "content": f"t{i}"} for i in range(3)]
    out = reranker.rerank("q", chunks, {"top_k": 2})
    assert [c["chunk_id"] for c in out] == ["c1", "c2"]


def test_rerank_preserves_chunk_metadata() -> None:
    reranker, client, _ = _make_reranker()
    client.rerank.return_value = _fake_response([(0, 0.7)])
    chunks = [{"chunk_id": "a", "content": "x", "heading_path": "Intro"}]
    out = reranker.rerank("q", chunks, {})
    assert out[0]["heading_path"] == "Intro"


# ---------------------------------------------------------------------------
# Empty input + failure policy
# ---------------------------------------------------------------------------

def test_rerank_empty_chunks_returns_empty() -> None:
    reranker, client, _ = _make_reranker()
    out = reranker.rerank("q", [], {})
    assert out == []
    client.rerank.assert_not_called()


def test_rerank_api_failure_falls_back_to_input_order_by_default() -> None:
    reranker, client, _ = _make_reranker(strict=False)
    client.rerank.side_effect = RuntimeError("bedrock down")
    chunks = [{"chunk_id": f"c{i}", "content": f"t{i}"} for i in range(5)]
    out = reranker.rerank("q", chunks, {"top_k": 3})
    assert [c["chunk_id"] for c in out] == ["c0", "c1", "c2"]


def test_rerank_api_failure_raises_when_strict() -> None:
    reranker, client, _ = _make_reranker(strict=True)
    client.rerank.side_effect = RuntimeError("bedrock down")
    with pytest.raises(RuntimeError, match="bedrock down"):
        reranker.rerank("q", [{"chunk_id": "a", "content": "x"}], {})
