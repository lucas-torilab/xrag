from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseTracer(ABC):
    """Abstract tracing interface for LLM observability backends."""

    @abstractmethod
    def setup(self) -> None:
        """Initialize the tracing backend.

        Called once at pipeline start. Implementations may set environment
        variables, initialize SDK clients, or perform other one-time setup.
        """
        raise NotImplementedError

    @abstractmethod
    def get_callbacks(self) -> list[Any]:
        """Return LangChain callback handlers to attach to LLM calls.

        Returns:
            A list of callback handlers. Empty list for backends that
            auto-trace via environment variables (e.g., LangSmith).
        """
        raise NotImplementedError

    def shutdown(self) -> None:
        """Flush any pending traces and release resources.

        Default implementation is a no-op. Override for backends that
        buffer traces asynchronously (e.g., LangFuse).
        """
        return None
