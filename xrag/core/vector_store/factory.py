from __future__ import annotations

from xrag.config.models import ProviderConfig
from xrag.config.settings import Settings
from xrag.core.vector_store.base import BaseVectorStore


def build_vector_store(config: ProviderConfig, *, settings: Settings) -> BaseVectorStore:
    """Build the configured vector store implementation.

    Provider modules are imported lazily so that consumers who don't need
    a particular backend (e.g. a retrieve-only wheel that lacks the
    `[chroma]` extra) don't pay the import cost or hit ImportError on
    `import xrag`.

    Args:
        config: Vector store provider config.
        settings: Resolved settings supplied by the caller. Mandatory —
            this factory sits below the orchestration boundary defined
            by issue #19, so it never reaches for a process-wide global.

    Returns:
        Concrete vector store implementation.
    """
    if config.provider == "chroma":
        try:
            from xrag.core.vector_store.chroma import ChromaVectorStore
        except ImportError as e:  # pragma: no cover — extras-gating
            raise ImportError(
                "Chroma support requires the [chroma] extra. "
                "Install with `pip install 'xrag[chroma]'`."
            ) from e
        return ChromaVectorStore(
            collection_name=config.options.get("collection_name", "default"),
            persist_directory=config.options.get("persist_directory"),
        )
    if config.provider == "qdrant":
        from xrag.core.vector_store.qdrant import QdrantVectorStore

        # Caller-supplied url/path/api_key win over settings; fall back
        # to settings only when the option is absent. The high-level Xrag
        # client always supplies one of url or path explicitly, and not
        # honouring that silently routes the request to whatever happens
        # to be in the env (or in-memory mode if nothing is set).
        return QdrantVectorStore(
            collection_name=config.options.get("collection_name", "default"),
            url=config.options.get("url") or settings.qdrant_url,
            api_key=config.options.get("api_key") or settings.qdrant_api_key,
            path=config.options.get("path"),
            prefer_grpc=config.options.get("prefer_grpc", False),
            distance=config.options.get("distance", "cosine"),
            settings=settings,
        )
    raise ValueError(f"unsupported vector store provider: {config.provider}")
