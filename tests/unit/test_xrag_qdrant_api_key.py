"""Tests for the ``qdrant_api_key`` parameter on ``Xrag.__init__``.

Issue #28: programmatic callers should be able to pass Qdrant Cloud
credentials directly without relying on env vars or a ``.env`` file.

Precedence: explicit param > ``settings.qdrant_api_key``.
In path mode the parameter is silently ignored.
"""

from __future__ import annotations

from unittest.mock import patch

from xrag import Xrag
from xrag.config.settings import Settings


def test_qdrant_api_key_stored() -> None:
    """``qdrant_api_key`` passed to the constructor is stored on the instance."""
    client = Xrag(qdrant_url="http://example:6333", qdrant_api_key="explicit-key")

    assert client._qdrant_api_key == "explicit-key"


def test_qdrant_api_key_passed_to_client() -> None:
    """An explicit ``qdrant_api_key`` reaches the underlying ``QdrantClient`` in URL mode."""
    client = Xrag(qdrant_url="http://example:6333", qdrant_api_key="explicit-key")

    with patch("qdrant_client.QdrantClient") as fake_ctor:
        fake_ctor.return_value = object()
        client._get_qdrant_client()

    kwargs = fake_ctor.call_args.kwargs
    assert kwargs.get("api_key") == "explicit-key"


def test_qdrant_api_key_falls_back_to_settings() -> None:
    """When no explicit key is given, ``settings.qdrant_api_key`` is used."""
    settings = Settings(qdrant_api_key="settings-key")
    client = Xrag(qdrant_url="http://example:6333", settings=settings)

    with patch("qdrant_client.QdrantClient") as fake_ctor:
        fake_ctor.return_value = object()
        client._get_qdrant_client()

    kwargs = fake_ctor.call_args.kwargs
    assert kwargs.get("api_key") == "settings-key"


def test_explicit_key_wins_over_settings() -> None:
    """An explicit ``qdrant_api_key`` takes precedence over ``settings.qdrant_api_key``."""
    settings = Settings(qdrant_api_key="settings-key")
    client = Xrag(
        qdrant_url="http://example:6333",
        qdrant_api_key="explicit-key",
        settings=settings,
    )

    with patch("qdrant_client.QdrantClient") as fake_ctor:
        fake_ctor.return_value = object()
        client._get_qdrant_client()

    kwargs = fake_ctor.call_args.kwargs
    assert kwargs.get("api_key") == "explicit-key"


def test_explicit_empty_string_key_wins_over_settings() -> None:
    """An explicit ``qdrant_api_key=""`` is distinct from ``None`` and must not
    fall back to ``settings.qdrant_api_key``.

    Guards against the ``or``-based precedence bug where an empty string is
    falsy and silently routes to the wrong tenant's credentials.
    """
    settings = Settings(qdrant_api_key="settings-key")
    client = Xrag(
        qdrant_url="http://example:6333",
        qdrant_api_key="",
        settings=settings,
    )

    with patch("qdrant_client.QdrantClient") as fake_ctor:
        fake_ctor.return_value = object()
        client._get_qdrant_client()

    kwargs = fake_ctor.call_args.kwargs
    assert kwargs.get("api_key") == ""


def test_qdrant_api_key_ignored_in_path_mode() -> None:
    """``qdrant_api_key`` is silently ignored when ``qdrant_path`` is used.

    Local/in-memory Qdrant has no auth; the key must not be forwarded.
    """
    client = Xrag(qdrant_path=":memory:", qdrant_api_key="should-be-ignored")

    with patch("qdrant_client.QdrantClient") as fake_ctor:
        fake_ctor.return_value = object()
        client._get_qdrant_client()

    call_kwargs = fake_ctor.call_args.kwargs
    assert "api_key" not in call_kwargs
