from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.config.models import ProviderConfig
from src.core.generation.factory import build_generator


def test_build_generator_raises_on_unsupported_provider() -> None:
    """Reject unknown generation provider names."""
    with pytest.raises(ValueError, match="unsupported generation provider"):
        build_generator(ProviderConfig(provider="unknown", options={}))


@patch("src.core.generation.openai.ChatOpenAI")
def test_build_generator_openai(mock_cls: MagicMock) -> None:
    """Build OpenAI generator from config."""
    mock_cls.return_value = MagicMock()
    generator = build_generator(
        ProviderConfig(provider="openai", options={"model": "gpt-4.1-mini", "temperature": 0.1})
    )
    assert generator is not None
    mock_cls.assert_called_once_with(model="gpt-4.1-mini", temperature=0.1)


@patch("src.core.generation.openai.ChatOpenAI")
def test_openai_generator_generate(mock_cls: MagicMock) -> None:
    """Generator produces answer from query and context chunks."""
    mock_response = MagicMock()
    mock_response.content = "$10 million"
    mock_instance = MagicMock()
    mock_instance.invoke.return_value = mock_response
    mock_cls.return_value = mock_instance

    generator = build_generator(ProviderConfig(provider="openai", options={}))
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
    mock_instance.invoke.assert_called_once()

    call_args = mock_instance.invoke.call_args[0][0]
    assert call_args[0][0] == "system"
    assert "Revenue was $10M" in call_args[1][1]
    assert "What was revenue?" in call_args[1][1]
