from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from tools.pipelines.rag_baseline import run_baseline_rag
from xrag.config.models import (
    AppConfig,
    PipelineConfig,
    ProviderConfig,
    RetrievalConfig,
    SourceConfig,
)


def _build_app_config() -> AppConfig:
    """Build a minimal config for baseline RAG tests."""
    return AppConfig(
        pipeline=PipelineConfig(name="test"),
        sources=[SourceConfig(path=Path("dummy.pdf"), doc_id="test")],
        parser=ProviderConfig(provider="unstructured", options={}),
        embedding=ProviderConfig(provider="openai", options={"model": "embed-test"}),
        retrieval=RetrievalConfig(
            provider="simple",
            options={"top_k": 2, "include_chunk_types": ["text", "table"]},
        ),
        generation=ProviderConfig(
            provider="openai",
            options={"model": "chat-test", "temperature": 0.0},
        ),
    )


@patch("tools.pipelines.rag_baseline.ChatOpenAI")
@patch("tools.pipelines.rag_baseline.InMemoryVectorStore")
@patch("tools.pipelines.rag_baseline.OpenAIEmbeddings")
def test_run_baseline_rag(
    mock_embeddings_cls: MagicMock,
    mock_vector_store_cls: MagicMock,
    mock_chat_cls: MagicMock,
    tmp_path: Path,
) -> None:
    """One-shot baseline RAG indexes chunks, retrieves docs, and generates an answer."""
    input_path = tmp_path / "chunks.json"
    input_path.write_text(
        json.dumps(
            {
                "schema_version": "1",
                "chunks": [
                    {
                        "chunk_id": "section-1",
                        "doc_id": "doc-1",
                        "chunk_type": "section",
                        "content": "Section parent",
                    },
                    {
                        "chunk_id": "text-1",
                        "doc_id": "doc-1",
                        "chunk_type": "text",
                        "content": "Revenue was $10 million.",
                    },
                    {
                        "chunk_id": "table-1",
                        "doc_id": "doc-1",
                        "chunk_type": "table",
                        "content": "Table: Revenue | $10 million",
                        "table_text_markdown": "| Revenue | $10 million |\n| --- | --- |",
                    },
                ],
            }
        )
    )

    mock_vector_store = MagicMock()
    mock_vector_store.similarity_search.return_value = [
        MagicMock(
            page_content="Revenue was $10 million.",
            metadata={"chunk_id": "text-1"},
        )
    ]
    mock_vector_store_cls.return_value = mock_vector_store

    mock_response = MagicMock()
    mock_response.content = "$10 million"
    mock_chat = MagicMock()
    mock_chat.invoke.return_value = mock_response
    mock_chat_cls.return_value = mock_chat

    result = run_baseline_rag(
        input_path=input_path,
        question="What was revenue?",
        config=_build_app_config(),
    )

    assert result.answer == "$10 million"
    assert result.model == "chat-test"
    assert result.indexed_chunks == 2
    assert result.retrieved_chunks == 1
    assert result.context_chunk_ids == ["text-1"]
    mock_embeddings_cls.assert_called_once()
    mock_vector_store.add_documents.assert_called_once()
    added_documents = mock_vector_store.add_documents.call_args[0][0]
    assert len(added_documents) == 2
    assert "Markdown table:" in added_documents[1].page_content
    mock_vector_store.similarity_search.assert_called_once_with("What was revenue?", k=2)
    mock_chat.invoke.assert_called_once()
