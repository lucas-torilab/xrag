from __future__ import annotations

from src.config.models import ProviderConfig
from src.core.vector_store.base import BaseVectorStore
from src.core.vector_store.chroma import ChromaVectorStore


def build_vector_store(config: ProviderConfig) -> BaseVectorStore:
    """Build the configured vector store implementation.

    Args:
        config: Vector store provider config.

    Returns:
        Concrete vector store implementation.
    """
    if config.provider == "chroma":
        return ChromaVectorStore(
            collection_name=config.options.get("collection_name", "default"),
            persist_directory=config.options.get("persist_directory"),
        )
    raise ValueError(f"unsupported vector store provider: {config.provider}")
