from __future__ import annotations

from src.config.models import ProviderConfig
from src.core.chunker.base import BaseChunker
from src.core.chunker.current import CurrentChunker
from src.core.chunker.ragflow import RagflowChunker


def build_chunker(config: ProviderConfig) -> BaseChunker:
    """Build the configured chunker implementation.

    Args:
        config: Chunker provider config.

    Returns:
        Concrete chunker implementation.
    """
    if config.provider == "current":
        return CurrentChunker()
    if config.provider == "ragflow":
        return RagflowChunker()
    raise ValueError(f"unsupported chunker provider: {config.provider}")
