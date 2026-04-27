from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseVectorStore(ABC):
    """Abstract vector store interface."""

    @abstractmethod
    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
        options: dict[str, Any],
    ) -> int:
        """Store chunks with their pre-computed embeddings.

        Args:
            chunks: Chunk records to store.
            embeddings: Embedding vectors, one per chunk.
            options: Provider-specific store options.

        Returns:
            The number of chunks stored.
        """
        raise NotImplementedError

    @abstractmethod
    def query(
        self,
        query_embedding: list[float],
        top_k: int,
        options: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Retrieve the top-k most similar chunks.

        Args:
            query_embedding: The query embedding vector.
            top_k: Maximum number of results to return.
            options: Provider-specific query options.

        Returns:
            Chunk dicts augmented with a ``score`` field, sorted by relevance.
        """
        raise NotImplementedError

    @abstractmethod
    def get_all(self) -> list[dict[str, Any]]:
        """Return all stored chunks without embeddings.

        Args:
            None.

        Returns:
            List of chunk dicts, each with at least ``chunk_id`` and ``content``.
        """
        raise NotImplementedError

    def scroll(
        self,
        *,
        filter: dict[str, Any] | None = None,
        limit: int = 50,
        offset: Any = None,
        with_vectors: bool = False,
    ) -> tuple[list[dict[str, Any]], Any]:
        """Cursor-paginated scan over stored chunks.

        Args:
            filter: Payload filter (same shape as ``query`` options['filter']).
            limit: Max chunks to return in this page.
            offset: Opaque cursor returned by a prior call. ``None`` starts
                from the beginning.
            with_vectors: When True, attach each chunk's embedding under
                the ``__embedding__`` payload key. Default False (large
                payloads — only on for export_chunks(include_embeddings=True)).

        Returns:
            ``(chunks, next_offset)``. ``next_offset is None`` ⇒ no more pages.

        Raises:
            NotImplementedError: Provider does not support cursor-paginated
                scrolling. Default in the base class so non-Qdrant providers
                fail explicitly rather than silently misbehaving.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement scroll(); "
            "use a Qdrant-backed store for documents.list_chunks / export_chunks"
        )

    def delete_by_filter(self, filter: dict[str, Any]) -> None:
        """Delete every point matching the payload filter.

        Required for ``documents.delete``. Default raises so non-Qdrant
        backends opt in deliberately rather than silently failing.

        Args:
            filter: Non-empty payload filter (e.g. ``{"document_id": "doc_..."}``).

        Raises:
            ValueError: ``filter`` is empty (refuse to delete the world).
            NotImplementedError: Provider has no filter-delete support.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement delete_by_filter(); "
            "use a Qdrant-backed store for documents.delete"
        )

    @abstractmethod
    def delete_collection(self) -> bool:
        """Delete the configured collection from the backend.

        Args:
            None.

        Returns:
            True if the collection existed and was deleted, False if the
            collection did not exist.
        """
        raise NotImplementedError

    def close(self) -> None:
        """Release any resources held by the store (file locks, sockets).

        Default no-op for in-process providers without persistent
        handles. Local Qdrant must override to drop its flock so a
        subsequent client (e.g. an indexer running in the same process
        right after a reset) can open the same path.
        """
        return
