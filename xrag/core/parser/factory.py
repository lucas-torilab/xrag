from __future__ import annotations

from xrag.config.models import ProviderConfig
from xrag.core.parser.base import BaseParser
from xrag.core.parser.unstructured import UnstructuredParser
from xrag.core.parser.unstructured_local import UnstructuredLocalParser


def build_parser(config: ProviderConfig) -> BaseParser:
    """Build the configured parser implementation.

    Args:
        config: Parser provider config.

    Returns:
        Concrete parser implementation.
    """
    if config.provider == "unstructured":
        return UnstructuredParser()
    if config.provider == "unstructured_local":
        return UnstructuredLocalParser()
    raise ValueError(f"unsupported parser provider: {config.provider}")
