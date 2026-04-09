from __future__ import annotations

from src.config.models import ProviderConfig
from src.core.parser.base import BaseParser
from src.core.parser.unstructured import UnstructuredParser


def build_parser(config: ProviderConfig) -> BaseParser:
    """Build the configured parser implementation.

    Args:
        config: Parser provider config.

    Returns:
        Concrete parser implementation.
    """
    if config.provider == "unstructured":
        return UnstructuredParser()
    raise ValueError(f"unsupported parser provider: {config.provider}")
