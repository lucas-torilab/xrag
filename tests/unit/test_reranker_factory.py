from __future__ import annotations

from unittest.mock import patch

import pytest

from src.config.models import ProviderConfig


def test_build_reranker_cohere_requires_api_key() -> None:
    """Factory raises when cohere provider is selected but COHERE_API_KEY is unset."""
    from src.core.reranker.factory import build_reranker

    with patch("src.core.reranker.factory.get_settings") as mock_get_settings:
        mock_get_settings.return_value.cohere_api_key = None
        with pytest.raises(ValueError, match="COHERE_API_KEY"):
            build_reranker(ProviderConfig(provider="cohere", options={}))


def test_build_reranker_cohere_uses_configured_model_and_strict() -> None:
    """Factory passes model + strict options through to CohereReranker."""
    from src.core.reranker.factory import build_reranker

    with patch("src.core.reranker.factory.get_settings") as mock_get_settings, \
         patch("cohere.Client"):
        mock_get_settings.return_value.cohere_api_key = "test-key"
        reranker = build_reranker(
            ProviderConfig(
                provider="cohere",
                options={"model": "rerank-english-v3.0", "strict": True},
            )
        )
    assert reranker._model == "rerank-english-v3.0"
    assert reranker._strict is True


def test_build_reranker_unknown_provider_raises() -> None:
    """Unknown reranker provider raises ValueError."""
    from src.core.reranker.factory import build_reranker

    with pytest.raises(ValueError, match="unsupported reranker provider"):
        build_reranker(ProviderConfig(provider="mystery", options={}))
