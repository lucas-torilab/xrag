from __future__ import annotations

from xrag.config.models import ProviderConfig
from xrag.config.settings import get_settings
from xrag.core.vector_store.base import BaseVectorStore
from xrag.core.vector_store.chroma import ChromaVectorStore
from xrag.core.vector_store.qdrant import QdrantVectorStore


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
    if config.provider == "qdrant":
        settings = get_settings()
        return QdrantVectorStore(
            collection_name=config.options.get("collection_name", "default"),
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
            path=config.options.get("path"),
            prefer_grpc=config.options.get("prefer_grpc", False),
            distance=config.options.get("distance", "cosine"),
        )
    raise ValueError(f"unsupported vector store provider: {config.provider}")
