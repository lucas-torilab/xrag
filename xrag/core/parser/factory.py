from __future__ import annotations

from xrag.config.models import ProviderConfig
from xrag.core.parser.base import BaseParser

_UNSTRUCTURED_HINT = (
    "Unstructured parser support requires the [parser-unstructured] extra. "
    "Install with `pip install 'xrag[parser-unstructured]'`."
)


def build_parser(config: ProviderConfig) -> BaseParser:
    """Build the configured parser implementation.

    Provider modules are imported lazily so consumers without the
    `[parser-unstructured]` extra can still `import xrag`.

    Args:
        config: Parser provider config.

    Returns:
        Concrete parser implementation.
    """
    if config.provider == "unstructured":
        try:
            from xrag.core.parser.unstructured import UnstructuredParser
        except ImportError as e:  # pragma: no cover — extras-gating
            raise ImportError(_UNSTRUCTURED_HINT) from e
        return UnstructuredParser()
    if config.provider == "unstructured_local":
        try:
            from xrag.core.parser.unstructured_local import UnstructuredLocalParser
        except ImportError as e:  # pragma: no cover — extras-gating
            raise ImportError(_UNSTRUCTURED_HINT) from e
        return UnstructuredLocalParser()
    raise ValueError(f"unsupported parser provider: {config.provider}")
