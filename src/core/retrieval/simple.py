from __future__ import annotations

from typing import Any

from src.core.embedding.base import BaseEmbedding
from src.core.retrieval.base import BaseRetriever
from src.core.vector_store.base import BaseVectorStore


class SimpleRetriever(BaseRetriever):
    """Naive vector-similarity retriever with no reranking."""

    def __init__(self, embedding: BaseEmbedding, vector_store: BaseVectorStore) -> None:
        self._embedding = embedding
        self._vector_store = vector_store

    def retrieve(self, query: str, options: dict[str, Any]) -> list[dict[str, Any]]:
        """Embed the query and retrieve top-k chunks by cosine similarity.

        Args:
            query: The user query string.
            options: Must include ``top_k`` (default 5).

        Returns:
            Ranked list of chunk dicts with scores.
        """
        top_k = options.get("top_k", 5)
        query_embedding = self._embedding.embed_query(query, options)
        return self._vector_store.query(query_embedding, top_k=top_k, options=options)
