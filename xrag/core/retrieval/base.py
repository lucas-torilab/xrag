from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseRetriever(ABC):
    """Abstract retriever interface."""

    @abstractmethod
    def retrieve(self, query: str, options: dict[str, Any]) -> list[dict[str, Any]]:
        """Retrieve relevant chunks for a query.

        Args:
            query: The user query string.
            options: Provider-specific retrieval options.

        Returns:
            Ranked list of chunk dicts with scores.
        """
        raise NotImplementedError
