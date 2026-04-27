from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from xrag.config.models import (
    AppConfig,
    PipelineConfig,
    ProviderConfig,
    RetrievalConfig,
    SourceConfig,
)
from xrag.pipelines.rag_query import run_rag_query, run_rag_query_batch


def _build_app_config() -> AppConfig:
    """Build a minimal AppConfig for RAG query tests."""
    return AppConfig(
        pipeline=PipelineConfig(name="test"),
        sources=[SourceConfig(path=Path("dummy.pdf"), doc_id="test")],
        parser=ProviderConfig(provider="unstructured", options={}),
        embedding=ProviderConfig(provider="openai", options={}),
        vector_store=ProviderConfig(provider="chroma", options={}),
        retrieval=RetrievalConfig(provider="simple", options={"top_k": 3}),
        generation=ProviderConfig(provider="openai", options={}),
    )


@patch("xrag.pipelines.rag_query.build_generator")
@patch("xrag.pipelines.rag_query.build_retriever")
@patch("xrag.pipelines.rag_query.build_vector_store")
@patch("xrag.pipelines.rag_query.build_embedding")
def test_run_rag_query(
    mock_build_emb: MagicMock,
    mock_build_vs: MagicMock,
    mock_build_ret: MagicMock,
    mock_build_gen: MagicMock,
) -> None:
    """Single RAG query returns structured result."""
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        {"chunk_id": "c1", "content": "Revenue $10M", "score": 0.9},
    ]
    mock_build_ret.return_value = mock_retriever

    mock_generator = MagicMock()
    mock_generator.generate.return_value = {
        "answer": "$10 million",
        "model": "gpt-4.1-mini",
        "context_chunk_ids": ["c1"],
    }
    mock_build_gen.return_value = mock_generator

    config = _build_app_config()
    result = run_rag_query(query="What is revenue?", config=config)

    assert result.query == "What is revenue?"
    assert result.answer == "$10 million"
    assert result.model == "gpt-4.1-mini"
    assert result.retrieved_chunks == 1
    assert result.context_chunk_ids == ["c1"]


@patch("xrag.pipelines.rag_query.build_generator")
@patch("xrag.pipelines.rag_query.build_retriever")
@patch("xrag.pipelines.rag_query.build_vector_store")
@patch("xrag.pipelines.rag_query.build_embedding")
def test_run_rag_query_batch(
    mock_build_emb: MagicMock,
    mock_build_vs: MagicMock,
    mock_build_ret: MagicMock,
    mock_build_gen: MagicMock,
    tmp_path: Path,
) -> None:
    """Batch RAG query processes JSONL input and writes results."""
    mock_retriever = MagicMock()
    mock_retriever.retrieve.return_value = [
        {"chunk_id": "c1", "content": "data", "score": 0.8},
    ]
    mock_build_ret.return_value = mock_retriever

    mock_generator = MagicMock()
    mock_generator.generate.return_value = {
        "answer": "answer",
        "model": "gpt-4.1-mini",
        "context_chunk_ids": ["c1"],
    }
    mock_build_gen.return_value = mock_generator

    input_path = tmp_path / "questions.jsonl"
    input_path.write_text(
        json.dumps({"question": "Q1"}) + "\n" + json.dumps({"question": "Q2"}) + "\n"
    )
    output_path = tmp_path / "results.jsonl"

    config = _build_app_config()
    results = run_rag_query_batch(
        input_path=input_path,
        output_path=output_path,
        config=config,
    )

    assert len(results) == 2
    assert output_path.exists()

    lines = output_path.read_text().strip().split("\n")
    assert len(lines) == 2
    first_result = json.loads(lines[0])
    assert first_result["query"] == "Q1"
    assert first_result["answer"] == "answer"


def test_run_rag_query_requires_embedding_config() -> None:
    """Missing ``config.embedding`` raises — silent fallback would risk drift."""
    config = AppConfig(
        pipeline=PipelineConfig(name="test"),
        sources=[SourceConfig(path=Path("dummy.pdf"), doc_id="test")],
        parser=ProviderConfig(provider="unstructured", options={}),
        embedding=None,
        vector_store=ProviderConfig(provider="chroma", options={}),
        retrieval=RetrievalConfig(provider="simple", options={"top_k": 3}),
        generation=ProviderConfig(provider="openai", options={}),
    )
    with pytest.raises(ValueError, match="config.embedding is required"):
        run_rag_query(query="Q?", config=config)


def test_run_rag_query_batch_requires_embedding_config(tmp_path: Path) -> None:
    """Same guard on the batch entry point."""
    input_path = tmp_path / "q.jsonl"
    input_path.write_text(json.dumps({"question": "Q1"}) + "\n")
    output_path = tmp_path / "out.jsonl"
    config = AppConfig(
        pipeline=PipelineConfig(name="test"),
        sources=[SourceConfig(path=Path("dummy.pdf"), doc_id="test")],
        parser=ProviderConfig(provider="unstructured", options={}),
        embedding=None,
        vector_store=ProviderConfig(provider="chroma", options={}),
        retrieval=RetrievalConfig(provider="simple", options={"top_k": 3}),
        generation=ProviderConfig(provider="openai", options={}),
    )
    with pytest.raises(ValueError, match="config.embedding is required"):
        run_rag_query_batch(input_path=input_path, output_path=output_path, config=config)
