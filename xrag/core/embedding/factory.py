from __future__ import annotations

from xrag.config.models import ProviderConfig
from xrag.config.settings import Settings
from xrag.core.embedding.base import BaseEmbedding
from xrag.core.embedding.openai import OpenAIEmbedding


def build_embedding(config: ProviderConfig, *, settings: Settings) -> BaseEmbedding:
    """Build the configured embedding implementation.

    Args:
        config: Embedding provider config.
        settings: Resolved settings supplied by the caller. Mandatory —
            this factory sits below the orchestration boundary defined
            by issue #19, so it never reaches for a process-wide global.

    Returns:
        Concrete embedding implementation.
    """
    if config.provider == "openai":
        model = config.options.get("model", "text-embedding-3-small")
        dimensions = config.options.get("dimensions")
        return OpenAIEmbedding(settings=settings, model=model, dimensions=dimensions)
    raise ValueError(f"unsupported embedding provider: {config.provider}")
