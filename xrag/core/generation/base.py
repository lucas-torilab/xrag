from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseGenerator(ABC):
    """Abstract answer generator interface."""

    @abstractmethod
    def generate(
        self, query: str, context_chunks: list[dict[str, Any]], options: dict[str, Any]
    ) -> dict[str, Any]:
        """Generate an answer given a query and retrieved context.

        Args:
            query: The user question.
            context_chunks: Retrieved chunk dicts providing context.
            options: Provider-specific generation options.

        Returns:
            Dict with at least ``answer``, ``model``, and ``context_chunk_ids`` keys.
        """
        raise NotImplementedError
