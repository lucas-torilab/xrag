from __future__ import annotations

import pytest

from xrag.config.models import ProviderConfig
from xrag.config.settings import Settings
from xrag.core.parser.factory import build_parser
from xrag.core.parser.unstructured import UnstructuredParser
from xrag.core.parser.unstructured_local import UnstructuredLocalParser


def test_build_parser_requires_settings_kwarg() -> None:
    """Below-boundary contract (issue #19): build_parser demands explicit
    ``settings`` kwarg.
    """
    with pytest.raises(TypeError):
        build_parser(ProviderConfig(provider="unstructured", options={}))  # type: ignore[call-arg]


def test_build_parser_returns_unstructured_parser() -> None:
    """Build the configured Unstructured parser implementation."""
    parser = build_parser(ProviderConfig(provider="unstructured", options={}), settings=Settings())

    assert isinstance(parser, UnstructuredParser)


def test_build_parser_returns_unstructured_local_parser() -> None:
    """Build the local-library Unstructured parser when requested."""
    parser = build_parser(
        ProviderConfig(provider="unstructured_local", options={}), settings=Settings()
    )

    assert isinstance(parser, UnstructuredLocalParser)


def test_build_parser_rejects_unknown_provider() -> None:
    """Reject unsupported parser providers."""
    with pytest.raises(ValueError, match="unsupported parser provider"):
        build_parser(ProviderConfig(provider="unknown", options={}), settings=Settings())
