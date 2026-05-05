from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from xrag.config.models import ProviderConfig
from xrag.config.settings import Settings
from xrag.core.embedding.factory import build_embedding


def test_build_embedding_requires_settings_kwarg() -> None:
    """Below-boundary contract (issue #19): factories must demand explicit
    ``settings``. Calling without it raises ``TypeError`` so the asymmetric
    boundary is enforced at the type level — no silent reach for a global.
    """
    with pytest.raises(TypeError):
        build_embedding(ProviderConfig(provider="openai", options={}))  # type: ignore[call-arg]


def test_build_embedding_raises_on_unsupported_provider() -> None:
    """Reject unknown embedding provider names."""
    with pytest.raises(ValueError, match="unsupported embedding provider"):
        build_embedding(ProviderConfig(provider="unknown", options={}), settings=Settings())


@patch("xrag.core.embedding.openai.OpenAIEmbeddings")
def test_build_embedding_openai(mock_cls: MagicMock) -> None:
    """Build OpenAI embedding provider from config."""
    mock_cls.return_value = MagicMock()
    embedding = build_embedding(
        ProviderConfig(provider="openai", options={"model": "text-embedding-3-small"}),
        settings=Settings(openai_api_key="test-key"),
    )
    assert embedding is not None
    mock_cls.assert_called_once()
    call_kwargs = mock_cls.call_args[1]
    assert call_kwargs["model"] == "text-embedding-3-small"
    assert call_kwargs["api_key"] == "test-key"


@patch("xrag.core.embedding.openai.OpenAIEmbeddings")
def test_openai_embedding_embed_texts(mock_cls: MagicMock) -> None:
    """Embed texts delegates to langchain embed_documents."""
    mock_instance = MagicMock()
    mock_instance.embed_documents.return_value = [[0.1, 0.2], [0.3, 0.4]]
    mock_cls.return_value = mock_instance

    embedding = build_embedding(ProviderConfig(provider="openai", options={}), settings=Settings())
    result = embedding.embed_texts(["hello", "world"], {})

    assert result == [[0.1, 0.2], [0.3, 0.4]]
    mock_instance.embed_documents.assert_called_once_with(["hello", "world"])


@patch("xrag.core.embedding.openai.OpenAIEmbeddings")
def test_openai_embedding_embed_query(mock_cls: MagicMock) -> None:
    """Embed query delegates to langchain embed_query."""
    mock_instance = MagicMock()
    mock_instance.embed_query.return_value = [0.5, 0.6]
    mock_cls.return_value = mock_instance

    embedding = build_embedding(ProviderConfig(provider="openai", options={}), settings=Settings())
    result = embedding.embed_query("test query", {})

    assert result == [0.5, 0.6]
    mock_instance.embed_query.assert_called_once_with("test query")


@patch("xrag.core.embedding.openai.OpenAIEmbeddings")
def test_openai_embedding_passes_dimensions_when_configured(mock_cls: MagicMock) -> None:
    """``dimensions`` option threads through to OpenAIEmbeddings for Matryoshka shrinking."""
    mock_cls.return_value = MagicMock()
    build_embedding(
        ProviderConfig(
            provider="openai",
            options={"model": "text-embedding-3-small", "dimensions": 512},
        ),
        settings=Settings(),
    )
    call_kwargs = mock_cls.call_args[1]
    assert call_kwargs["model"] == "text-embedding-3-small"
    assert call_kwargs["dimensions"] == 512


@patch("xrag.core.embedding.openai.OpenAIEmbeddings")
def test_openai_embedding_omits_dimensions_when_not_configured(mock_cls: MagicMock) -> None:
    """No ``dimensions`` option → not forwarded; model keeps natural dim."""
    mock_cls.return_value = MagicMock()
    build_embedding(
        ProviderConfig(provider="openai", options={"model": "text-embedding-3-small"}),
        settings=Settings(),
    )
    call_kwargs = mock_cls.call_args[1]
    assert "dimensions" not in call_kwargs


@patch("xrag.core.embedding.openai.OpenAIEmbeddings")
def test_openai_embedding_exposes_model_name(mock_cls: MagicMock) -> None:
    """``model_name`` returns the configured model — used by the drift check."""
    mock_cls.return_value = MagicMock()
    embedding = build_embedding(
        ProviderConfig(provider="openai", options={"model": "text-embedding-3-large"}),
        settings=Settings(),
    )
    assert embedding.model_name == "text-embedding-3-large"


@patch("xrag.core.embedding.openai.OpenAIEmbeddings")
def test_openai_embedding_pins_openai_api_type_none(mock_cls: MagicMock) -> None:
    """``openai_api_type=None`` is always forwarded — locks the kwarg.

    Companion to ``test_openai_embedding_immune_to_azure_env``. That test
    proves the live behaviour against the real ``langchain-openai`` class;
    this one locks the construction contract so a future refactor can't
    silently drop the kwarg and re-introduce the issue #41 crash.
    """
    mock_cls.return_value = MagicMock()
    build_embedding(
        ProviderConfig(provider="openai", options={"model": "text-embedding-3-small"}),
        settings=Settings(openai_api_key="sk-test"),
    )
    call_kwargs = mock_cls.call_args[1]
    assert call_kwargs["openai_api_type"] is None


def test_openai_embedding_immune_to_azure_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Construction must not crash when ``OPENAI_API_TYPE=azure`` leaks from env.

    Regression test for issue #41. ``langchain-openai``'s ``OpenAIEmbeddings``
    reads ``OPENAI_API_TYPE`` from the process env via a ``default_factory`` and
    raises a Pydantic ``ValidationError`` ("please use AzureOpenAIEmbeddings")
    if it sees ``"azure"``. The fix pins ``openai_api_type=None`` so the env
    read is suppressed regardless of the host's other Azure config.

    Uses the real ``OpenAIEmbeddings`` class (no mock) — the validation gate
    runs at ``__init__``, so no network call is involved.
    """
    monkeypatch.setenv("OPENAI_API_TYPE", "azure")

    embedding = build_embedding(
        ProviderConfig(provider="openai", options={"model": "text-embedding-3-small"}),
        settings=Settings(openai_api_key="sk-test"),
    )
    assert embedding is not None
