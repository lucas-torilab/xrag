from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from xrag.config.models import ProviderConfig
from xrag.config.settings import Settings
from xrag.core.generation.factory import build_generator


def test_build_generator_requires_settings_kwarg() -> None:
    """Below-boundary contract (issue #19): build_generator demands explicit
    ``settings`` kwarg.
    """
    with pytest.raises(TypeError):
        build_generator(ProviderConfig(provider="openai", options={}))  # type: ignore[call-arg]


def test_build_generator_raises_on_unsupported_provider() -> None:
    """Reject unknown generation provider names."""
    with pytest.raises(ValueError, match="unsupported generation provider"):
        build_generator(ProviderConfig(provider="unknown", options={}), settings=Settings())


@patch("xrag.core.generation.openai.ChatOpenAI")
def test_build_generator_openai(mock_cls: MagicMock) -> None:
    """Build OpenAI generator from config."""
    mock_cls.return_value = MagicMock()
    generator = build_generator(
        ProviderConfig(provider="openai", options={"model": "gpt-4.1-mini", "temperature": 0.1}),
        settings=Settings(openai_api_key="test-key"),
    )
    assert generator is not None
    mock_cls.assert_called_once()
    call_kwargs = mock_cls.call_args[1]
    assert call_kwargs["model"] == "gpt-4.1-mini"
    assert call_kwargs["temperature"] == 0.1
    assert call_kwargs["api_key"] == "test-key"


@patch("xrag.core.generation.openai.ChatOpenAI")
def test_openai_generator_generate(mock_cls: MagicMock) -> None:
    """Generator produces answer from query and context chunks via LCEL chain."""
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    # The chain pipes `prompt | client | StrOutputParser`. Build a stand-in
    # runnable that returns an AIMessage so StrOutputParser can extract the
    # string content.
    fake_llm = RunnableLambda(lambda _: AIMessage(content="$10 million"))
    mock_cls.return_value = fake_llm

    generator = build_generator(ProviderConfig(provider="openai", options={}), settings=Settings())
    result = generator.generate(
        query="What was revenue?",
        context_chunks=[
            {"chunk_id": "c1", "content": "Revenue was $10M in FY2023."},
            {"chunk_id": "c2", "content": "Expenses were $5M."},
        ],
        options={},
    )

    assert result["answer"] == "$10 million"
    assert result["model"] == "gpt-4.1-mini"
    assert result["context_chunk_ids"] == ["c1", "c2"]
