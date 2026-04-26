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
