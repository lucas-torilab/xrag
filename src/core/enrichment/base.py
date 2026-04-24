from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseEnricher(ABC):
    """Abstract interface for one enrichment step."""

    @abstractmethod
    def enrich(
        self,
        chunks: list[dict[str, Any]],
        options: dict[str, Any],
        context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Return enriched chunks for one pipeline step.

        Args:
            chunks: Flat chunk list.
            options: Step-specific options.
            context: Shared mutable pipeline context.

        Returns:
            Enriched chunk list.
        """
        raise NotImplementedError
