from __future__ import annotations

import pytest

from src.config.models import ProviderConfig
from src.core.parser.factory import build_parser
from src.core.parser.unstructured import UnstructuredParser


def test_build_parser_returns_unstructured_parser() -> None:
    """Build the configured Unstructured parser implementation."""
    parser = build_parser(ProviderConfig(provider="unstructured", options={}))

    assert isinstance(parser, UnstructuredParser)


def test_build_parser_rejects_unknown_provider() -> None:
    """Reject unsupported parser providers."""
    with pytest.raises(ValueError, match="unsupported parser provider"):
        build_parser(ProviderConfig(provider="unknown", options={}))
