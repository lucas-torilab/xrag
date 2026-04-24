from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.core.vector_store.base import BaseVectorStore

_POINT_ID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


class QdrantVectorStore(BaseVectorStore):
    """Qdrant vector store provider.

    Supports three deployment modes, selected by constructor args:

    * ``path=":memory:"`` — in-process, in-memory storage (tests, experiments).
    * ``path="<dir>"`` — local on-disk persistent storage.
    * ``url="..."`` with optional ``api_key`` — remote server or Qdrant Cloud.

    Collection creation is deferred until the first ``add_chunks`` call so the
    vector dimension can be inferred from the embeddings.
    """

    def __init__(
        self,
        collection_name: str = "default",
        url: str | None = None,
        api_key: str | None = None,
        path: str | None = None,
        prefer_grpc: bool = False,
        distance: str = "cosine",
    ) -> None:
        if path is not None:
            if path == ":memory:":
                self._client = QdrantClient(location=":memory:")
            else:
                self._client = QdrantClient(path=path)
        elif url is not None:
            self._client = QdrantClient(url=url, api_key=api_key, prefer_grpc=prefer_grpc)
        else:
            self._client = QdrantClient(location=":memory:")
        self._collection_name = collection_name
        self._distance = _resolve_distance(distance)

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
        options: dict[str, Any],
    ) -> int:
        """Store chunks with embeddings in Qdrant.

        Args:
            chunks: Chunk records with at least ``chunk_id`` and ``content`` fields.
            embeddings: Embedding vectors, one per chunk.
            options: Provider-specific options (unused).

        Returns:
            The number of chunks stored.
        """
        if not chunks:
            return 0
        self._ensure_collection(len(embeddings[0]))

        points: list[PointStruct] = []
        for chunk, vector in zip(chunks, embeddings, strict=True):
            chunk_id = str(chunk.get("chunk_id", ""))
            points.append(
                PointStruct(
                    id=_point_id(chunk_id),
                    vector=vector,
                    payload=_build_payload(chunk),
                )
            )
        self._client.upsert(
            collection_name=self._collection_name,
            points=points,
            wait=True,
        )
        return len(points)

    def query(
        self,
        query_embedding: list[float],
        top_k: int,
        options: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Retrieve top-k chunks by vector similarity from Qdrant.

        Args:
            query_embedding: The query embedding vector.
            top_k: Maximum number of results.
            options: Provider-specific options (unused).

        Returns:
            Chunk dicts with ``score``, ``chunk_id``, ``content``, and metadata fields.
        """
        response = self._client.query_points(
            collection_name=self._collection_name,
            query=query_embedding,
            limit=top_k,
            with_payload=True,
        )

        chunks: list[dict[str, Any]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            payload["score"] = float(point.score)
            chunks.append(payload)
        return chunks

    def get_all(self) -> list[dict[str, Any]]:
        """Return all stored chunks from Qdrant without embeddings.

        Args:
            None.

        Returns:
            List of chunk dicts with ``chunk_id``, ``content``, and metadata fields.
        """
        results: list[dict[str, Any]] = []
        offset: Any = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection_name,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                results.append(dict(point.payload or {}))
            if offset is None:
                break
        return results

    def _ensure_collection(self, vector_size: int) -> None:
        """Create the target collection if it does not already exist."""
        if self._client.collection_exists(self._collection_name):
            return
        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config=VectorParams(size=vector_size, distance=self._distance),
        )


def _point_id(chunk_id: str) -> str:
    """Derive a deterministic UUID string from a chunk_id for use as a Qdrant point ID.

    Qdrant requires point IDs to be unsigned ints or UUIDs; our chunk IDs are
    arbitrary strings like ``doc_id:chunk:1``, so we hash them into UUID5.

    Args:
        chunk_id: The original chunk identifier.

    Returns:
        A UUID string usable as a Qdrant point ID.
    """
    if not chunk_id:
        return str(uuid.uuid4())
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, chunk_id))


def _build_payload(chunk: dict[str, Any]) -> dict[str, Any]:
    """Build a Qdrant payload from a chunk record, dropping null values."""
    return {key: value for key, value in chunk.items() if value is not None}


def _resolve_distance(name: str) -> Distance:
    """Resolve a distance name to the Qdrant ``Distance`` enum value."""
    key = name.lower()
    table = {
        "cosine": Distance.COSINE,
        "dot": Distance.DOT,
        "euclid": Distance.EUCLID,
        "euclidean": Distance.EUCLID,
        "manhattan": Distance.MANHATTAN,
    }
    if key not in table:
        raise ValueError(f"unsupported qdrant distance metric: {name}")
    return table[key]
