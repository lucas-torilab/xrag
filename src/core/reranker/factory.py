from __future__ import annotations

from src.config.models import ProviderConfig
from src.config.settings import get_settings
from src.core.reranker.base import BaseReranker
from src.core.reranker.cohere import CohereReranker


def build_reranker(config: ProviderConfig) -> BaseReranker:
    """Build the configured reranker implementation.

    Args:
        config: Reranker provider config (typically nested under
            ``retrieval.reranker`` in YAML).

    Returns:
        Concrete reranker instance.

    Raises:
        ValueError: If the provider name is not recognized, or if the
            provider requires a credential that is missing from settings.
    """
    if config.provider == "cohere":
        settings = get_settings()
        if not settings.cohere_api_key:
            raise ValueError(
                "cohere reranker requires COHERE_API_KEY in settings/.env"
            )
        return CohereReranker(
            api_key=settings.cohere_api_key,
            model=config.options.get("model", "rerank-v3.5"),
            strict=config.options.get("strict", False),
        )
    raise ValueError(f"unsupported reranker provider: {config.provider}")
