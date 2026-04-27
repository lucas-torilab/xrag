from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseEvaluator(ABC):
    """Abstract RAG evaluation interface."""

    @abstractmethod
    def evaluate(self, results: list[dict[str, Any]], options: dict[str, Any]) -> dict[str, Any]:
        """Score a batch of RAG results.

        Args:
            results: List of dicts with ``query``, ``answer``, ``contexts``,
                and ``ground_truth`` keys.
            options: Provider-specific evaluation options.

        Returns:
            Dict with ``scores`` (aggregate metrics) and ``per_question`` (per-item breakdowns).
        """
        raise NotImplementedError
