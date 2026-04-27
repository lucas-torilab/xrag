from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseChunker(ABC):
    """Abstract chunker interface."""

    @abstractmethod
    def run(
        self, doc_id: str | None, elements: list[dict[str, Any]], options: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Build chunks from normalized parser elements.

        Args:
            doc_id: Optional document identifier.
            elements: Normalized parser elements for one document.
            options: Provider-specific chunker options.

        Returns:
            A list of chunk records.
        """
        raise NotImplementedError
