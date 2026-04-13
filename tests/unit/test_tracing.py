from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from src.config.models import ProviderConfig
from src.core.tracing.factory import build_tracer
from src.core.tracing.langfuse import LangFuseTracer
from src.core.tracing.langsmith import LangSmithTracer
from src.core.tracing.noop import NoopTracer


def test_build_tracer_returns_noop_for_none() -> None:
    """Return NoopTracer when config is None."""
    tracer = build_tracer(None)
    assert isinstance(tracer, NoopTracer)
    assert tracer.get_callbacks() == []


def test_build_tracer_returns_noop_for_none_provider() -> None:
    """Return NoopTracer when provider is explicitly 'none'."""
    tracer = build_tracer(ProviderConfig(provider="none", options={}))
    assert isinstance(tracer, NoopTracer)


def test_build_tracer_returns_langsmith() -> None:
    """Return LangSmithTracer for langsmith provider."""
    tracer = build_tracer(
        ProviderConfig(provider="langsmith", options={"project": "test"})
    )
    assert isinstance(tracer, LangSmithTracer)


def test_build_tracer_returns_langfuse() -> None:
    """Return LangFuseTracer for langfuse provider."""
    tracer = build_tracer(
        ProviderConfig(provider="langfuse", options={"session_name": "test"})
    )
    assert isinstance(tracer, LangFuseTracer)


def test_build_tracer_raises_on_unknown_provider() -> None:
    """Reject unknown tracing provider names."""
    with pytest.raises(ValueError, match="unsupported tracing provider"):
        build_tracer(ProviderConfig(provider="unknown", options={}))


def test_noop_tracer_returns_empty_callbacks() -> None:
    """NoopTracer setup and callbacks are no-ops."""
    tracer = NoopTracer()
    tracer.setup()
    assert tracer.get_callbacks() == []
    tracer.shutdown()


def test_langsmith_tracer_sets_env_vars(monkeypatch: pytest.MonkeyPatch) -> None:
    """LangSmith tracer sets LangChain tracing env vars."""
    from src.config.settings import get_settings

    monkeypatch.setenv("LANGSMITH_API_KEY", "test-key")
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    monkeypatch.delenv("LANGSMITH_PROJECT", raising=False)
    get_settings.cache_clear()

    tracer = LangSmithTracer(project="my-project", session="run-1")
    tracer.setup()

    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "test-key"
    assert os.environ["LANGSMITH_PROJECT"] == "my-project"
    assert os.environ["LANGSMITH_SESSION"] == "run-1"
    assert tracer.get_callbacks() == []

    get_settings.cache_clear()


def test_langsmith_tracer_skips_when_no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """LangSmith tracer is a no-op when the API key is missing."""
    from src.config.settings import get_settings

    # setenv with empty string overrides both the env var and .env file value
    monkeypatch.setenv("LANGSMITH_API_KEY", "")
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    get_settings.cache_clear()

    tracer = LangSmithTracer()
    tracer.setup()

    assert os.environ.get("LANGSMITH_TRACING") != "true"
    assert tracer.get_callbacks() == []

    get_settings.cache_clear()


def test_langfuse_tracer_skips_when_no_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """LangFuse tracer is a no-op when keys are missing."""
    from src.config.settings import get_settings

    # setenv with empty string overrides both the env var and .env file value
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    get_settings.cache_clear()

    tracer = LangFuseTracer()
    tracer.setup()

    assert tracer.get_callbacks() == []

    get_settings.cache_clear()


@patch("src.core.tracing.langfuse.get_settings")
def test_langfuse_tracer_creates_handler_when_keys_present(
    mock_settings: MagicMock,
) -> None:
    """LangFuse tracer creates a CallbackHandler when keys are present."""
    mock_settings.return_value = MagicMock(
        langfuse_public_key="pub-key",
        langfuse_secret_key="secret-key",
        langfuse_base_url="https://test.langfuse.com",
    )

    mock_langfuse = MagicMock()
    mock_handler = MagicMock()

    with (
        patch.dict(
            "sys.modules",
            {
                "langfuse": MagicMock(Langfuse=MagicMock(return_value=mock_langfuse)),
                "langfuse.langchain": MagicMock(
                    CallbackHandler=MagicMock(return_value=mock_handler)
                ),
            },
        ),
    ):
        tracer = LangFuseTracer(session_name="test-session")
        tracer.setup()

        callbacks = tracer.get_callbacks()
        assert callbacks == [mock_handler]

        tracer.shutdown()
        mock_langfuse.flush.assert_called_once()
