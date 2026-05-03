from __future__ import annotations

from unittest.mock import patch

import pytest

from xrag.config.models import ProviderConfig
from xrag.config.settings import Settings


def test_build_reranker_requires_settings_kwarg() -> None:
    """Below-boundary contract (issue #19): build_reranker demands an
    explicit ``settings`` kwarg. Calling without it raises ``TypeError``
    so the asymmetric boundary is enforced at the type level.
    """
    from xrag.core.reranker.factory import build_reranker

    with pytest.raises(TypeError):
        build_reranker(ProviderConfig(provider="cohere", options={}))  # type: ignore[call-arg]


def test_build_reranker_cohere_requires_api_key() -> None:
    """Factory raises when cohere provider is selected but COHERE_API_KEY is unset."""
    from xrag.core.reranker.factory import build_reranker

    with pytest.raises(ValueError, match="COHERE_API_KEY"):
        build_reranker(
            ProviderConfig(provider="cohere", options={}),
            settings=Settings(cohere_api_key=None),
        )


def test_build_reranker_cohere_uses_configured_model_and_strict() -> None:
    """Factory passes model + strict options through to CohereReranker."""
    from xrag.core.reranker.factory import build_reranker

    with patch("cohere.Client"):
        reranker = build_reranker(
            ProviderConfig(
                provider="cohere",
                options={"model": "rerank-english-v3.0", "strict": True},
            ),
            settings=Settings(cohere_api_key="test-key"),
        )
    assert reranker._model == "rerank-english-v3.0"
    assert reranker._strict is True


def test_build_reranker_unknown_provider_raises() -> None:
    """Unknown reranker provider raises ValueError."""
    from xrag.core.reranker.factory import build_reranker

    with pytest.raises(ValueError, match="unsupported reranker provider"):
        build_reranker(ProviderConfig(provider="mystery", options={}), settings=Settings())


def test_build_reranker_bedrock_cohere_uses_settings_region_as_fallback() -> None:
    """Factory falls back to AWS_REGION from settings when options omits region."""
    from xrag.core.reranker.factory import build_reranker

    with patch("boto3.client") as mock_boto3_client:
        build_reranker(
            ProviderConfig(provider="aws_bedrock_cohere", options={}),
            settings=Settings(aws_region="ap-northeast-1"),
        )
    _, kwargs = mock_boto3_client.call_args
    assert kwargs["region_name"] == "ap-northeast-1"


def test_build_reranker_bedrock_cohere_options_region_overrides_settings() -> None:
    """options.region wins over AWS_REGION when both are set."""
    from xrag.core.reranker.factory import build_reranker

    with patch("boto3.client") as mock_boto3_client:
        build_reranker(
            ProviderConfig(
                provider="aws_bedrock_cohere",
                options={"region": "us-west-2"},
            ),
            settings=Settings(aws_region="ap-northeast-1"),
        )
    _, kwargs = mock_boto3_client.call_args
    assert kwargs["region_name"] == "us-west-2"
