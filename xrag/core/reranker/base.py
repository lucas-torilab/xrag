from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseReranker(ABC):
    """Abstract reranker interface.

    Reorders retrieved chunks by relevance to the query and optionally
    truncates to ``top_k``. Implementations are expected to be safe on empty
    input and to degrade gracefully on transient backend failures (see each
    provider for policy; the default across providers is fall-back to input
    order with a logged warning, with an opt-in ``strict`` mode that raises).
    """

    @abstractmethod
    def rerank(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        options: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Rerank chunks by query relevance.

        Args:
            query: The user query string.
            chunks: Candidate chunks from an upstream retriever. Each chunk
                is expected to carry a ``content_with_weight`` or ``content``
                field; other keys are preserved.
            options: Provider-specific options. ``top_k`` caps the returned
                count (default: return all chunks, reordered).

        Returns:
            Chunks sorted by rerank score (highest first), truncated to
            ``top_k`` when set. Each returned chunk has ``rerank_score``
            added and ``score`` overwritten to the rerank score so downstream
            sorting works without provider-awareness.
        """
        raise NotImplementedError
