from __future__ import annotations

from typing import Any

from xrag.config.models import ProviderConfig
from xrag.config.settings import Settings
from xrag.core.generation.base import BaseGenerator
from xrag.core.generation.openai import OpenAIGenerator


def build_generator(
    config: ProviderConfig,
    *,
    settings: Settings,
    callbacks: list[Any] | None = None,
) -> BaseGenerator:
    """Build the configured answer generator implementation.

    Args:
        config: Generation provider config.
        settings: Resolved settings supplied by the caller. Mandatory —
            this factory sits below the orchestration boundary defined
            by issue #19, so it never reaches for a process-wide global.
        callbacks: Optional LangChain callback handlers for tracing.

    Returns:
        Concrete generator implementation.
    """
    if config.provider == "openai":
        return OpenAIGenerator(
            settings=settings,
            model=config.options.get("model", "gpt-4.1-mini"),
            temperature=config.options.get("temperature", 0.1),
            callbacks=callbacks,
        )
    raise ValueError(f"unsupported generation provider: {config.provider}")
