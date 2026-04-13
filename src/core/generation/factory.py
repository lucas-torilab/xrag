from __future__ import annotations

from src.config.models import ProviderConfig
from src.core.generation.base import BaseGenerator
from src.core.generation.openai import OpenAIGenerator


def build_generator(config: ProviderConfig) -> BaseGenerator:
    """Build the configured answer generator implementation.

    Args:
        config: Generation provider config.

    Returns:
        Concrete generator implementation.
    """
    if config.provider == "openai":
        return OpenAIGenerator(
            model=config.options.get("model", "gpt-4.1-mini"),
            temperature=config.options.get("temperature", 0.1),
        )
    raise ValueError(f"unsupported generation provider: {config.provider}")
