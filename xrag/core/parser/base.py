from __future__ import annotations

from abc import ABC, abstractmethod

from xrag.config.models import SourceConfig
from xrag.models.result import ParseBundle


class BaseParser(ABC):
    """Abstract parser interface."""

    @abstractmethod
    def run(self, sources: list[SourceConfig], options: dict) -> ParseBundle:
        """Parse source documents into raw parser output.

        Args:
            sources: Source file declarations.
            options: Provider-specific parser options.

        Returns:
            Parsed output bundle.
        """
        raise NotImplementedError
