"""Base contract for enrichment steps."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from xrag.config.settings import Settings


class BaseEnricher(ABC):
    """Transform chunks during an enrichment pipeline step."""

    def __init__(self, *, settings: Settings) -> None:
        """Construct an enricher with explicit settings.

        Below-boundary contract (issue #19): every enricher takes its
        ``Settings`` instance from the caller, never reaching for a
        process-wide global.
        """
        self._settings = settings

    @abstractmethod
    def enrich(
        self,
        chunks: list[dict[str, Any]],
        options: dict[str, Any],
        context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Return the chunk list after applying one enrichment step.

        Args:
            chunks: Flat chunk list.
            options: Step-specific options.
            context: Shared mutable pipeline context.

        Returns:
            Enriched chunk list.
        """
        raise NotImplementedError
