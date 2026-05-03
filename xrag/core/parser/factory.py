from __future__ import annotations

from xrag.config.models import ProviderConfig
from xrag.config.settings import Settings
from xrag.core.parser.base import BaseParser


def build_parser(config: ProviderConfig, *, settings: Settings) -> BaseParser:
    """Build the configured parser implementation.

    Provider modules are imported lazily so consumers without the
    local Unstructured extra can still `import xrag`.

    Args:
        config: Parser provider config.
        settings: Resolved settings supplied by the caller. Mandatory —
            this factory sits below the orchestration boundary defined
            by issue #19, so it never reaches for a process-wide global.

    Returns:
        Concrete parser implementation.
    """
    if config.provider == "unstructured":
        from xrag.core.parser.unstructured import UnstructuredParser

        return UnstructuredParser(settings=settings)
    if config.provider == "unstructured_local":
        from xrag.core.parser.unstructured_local import UnstructuredLocalParser

        return UnstructuredLocalParser()
    raise ValueError(f"unsupported parser provider: {config.provider}")
