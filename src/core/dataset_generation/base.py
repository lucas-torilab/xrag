from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseDatasetGenerator(ABC):
    """Abstract dataset generator interface."""

    @abstractmethod
    def run(
        self, chunks: list[dict[str, Any]], options: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Generate QA items from chunk records.

        Args:
            chunks: Flattened list of chunk dicts from chunks.json.
            options: Provider-specific generation options.

        Returns:
            A list of QA example dicts matching the output schema.
        """
        raise NotImplementedError
