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
from xrag.core.embedding.base import BaseEmbedding
from xrag.core.generation.base import BaseGenerator
from xrag.core.retrieval.base import BaseRetriever
from xrag.core.vector_store.base import BaseVectorStore
from xrag.pipelines.rag import run_rag, run_rag_batch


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


@patch("xrag.pipelines.rag.build_generator")
@patch("xrag.pipelines.rag.build_retriever")
@patch("xrag.pipelines.rag.build_vector_store")
@patch("xrag.pipelines.rag.build_embedding")
def test_run_rag(
    mock_build_emb: MagicMock,
    mock_build_vs: MagicMock,
    mock_build_ret: MagicMock,
    mock_build_gen: MagicMock,
) -> None:
    """Single RAG query returns structured result."""
    mock_build_emb.return_value = MagicMock(spec=BaseEmbedding)
    mock_build_vs.return_value = MagicMock(spec=BaseVectorStore)
    mock_retriever = MagicMock(spec=BaseRetriever)
    mock_retriever.retrieve.return_value = [
        {"chunk_id": "c1", "content": "Revenue $10M", "score": 0.9},
    ]
    mock_build_ret.return_value = mock_retriever

    mock_generator = MagicMock(spec=BaseGenerator)
    mock_generator.generate.return_value = {
        "answer": "$10 million",
        "model": "gpt-4.1-mini",
        "context_chunk_ids": ["c1"],
    }
    mock_build_gen.return_value = mock_generator

    config = _build_app_config()
    result = run_rag(query="What is revenue?", config=config)

    assert result.query == "What is revenue?"
    assert result.answer == "$10 million"
    assert result.model == "gpt-4.1-mini"
    assert result.retrieved_chunks == 1
    assert result.context_chunk_ids == ["c1"]


@patch("xrag.pipelines.rag.build_generator")
@patch("xrag.pipelines.rag.build_retriever")
@patch("xrag.pipelines.rag.build_vector_store")
@patch("xrag.pipelines.rag.build_embedding")
def test_run_rag_batch(
    mock_build_emb: MagicMock,
    mock_build_vs: MagicMock,
    mock_build_ret: MagicMock,
    mock_build_gen: MagicMock,
    tmp_path: Path,
) -> None:
    """Batch RAG query processes JSONL input and writes results."""
    mock_build_emb.return_value = MagicMock(spec=BaseEmbedding)
    mock_build_vs.return_value = MagicMock(spec=BaseVectorStore)
    mock_retriever = MagicMock(spec=BaseRetriever)
    mock_retriever.retrieve.return_value = [
        {"chunk_id": "c1", "content": "data", "score": 0.8},
    ]
    mock_build_ret.return_value = mock_retriever

    mock_generator = MagicMock(spec=BaseGenerator)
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
    results = run_rag_batch(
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


def test_run_rag_requires_embedding_config() -> None:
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
        run_rag(query="Q?", config=config)


def test_run_rag_batch_requires_embedding_config(tmp_path: Path) -> None:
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
        run_rag_batch(input_path=input_path, output_path=output_path, config=config)


# --- P0 #2: symmetric fail-fast across vector_store/retrieval/generation ---


def test_run_rag_requires_vector_store_config() -> None:
    """Missing ``config.vector_store`` raises — same drift risk as embedding."""
    config = AppConfig(
        pipeline=PipelineConfig(name="test"),
        sources=[SourceConfig(path=Path("dummy.pdf"), doc_id="test")],
        parser=ProviderConfig(provider="unstructured", options={}),
        embedding=ProviderConfig(provider="openai", options={}),
        vector_store=None,
        retrieval=RetrievalConfig(provider="simple", options={"top_k": 3}),
        generation=ProviderConfig(provider="openai", options={}),
    )
    with pytest.raises(ValueError, match="config.vector_store is required"):
        run_rag(query="Q?", config=config)


def test_run_rag_requires_retrieval_config() -> None:
    """Missing ``config.retrieval`` raises rather than silently defaulting."""
    config = AppConfig(
        pipeline=PipelineConfig(name="test"),
        sources=[SourceConfig(path=Path("dummy.pdf"), doc_id="test")],
        parser=ProviderConfig(provider="unstructured", options={}),
        embedding=ProviderConfig(provider="openai", options={}),
        vector_store=ProviderConfig(provider="chroma", options={}),
        retrieval=None,
        generation=ProviderConfig(provider="openai", options={}),
    )
    with pytest.raises(ValueError, match="config.retrieval is required"):
        run_rag(query="Q?", config=config)


def test_run_rag_requires_generation_config() -> None:
    """Missing ``config.generation`` raises rather than silently defaulting."""
    config = AppConfig(
        pipeline=PipelineConfig(name="test"),
        sources=[SourceConfig(path=Path("dummy.pdf"), doc_id="test")],
        parser=ProviderConfig(provider="unstructured", options={}),
        embedding=ProviderConfig(provider="openai", options={}),
        vector_store=ProviderConfig(provider="chroma", options={}),
        retrieval=RetrievalConfig(provider="simple", options={"top_k": 3}),
        generation=None,
    )
    with pytest.raises(ValueError, match="config.generation is required"):
        run_rag(query="Q?", config=config)


def test_run_rag_batch_requires_vector_store_config(tmp_path: Path) -> None:
    """Batch entry point also rejects a missing vector_store."""
    input_path = tmp_path / "q.jsonl"
    input_path.write_text(json.dumps({"question": "Q1"}) + "\n")
    output_path = tmp_path / "out.jsonl"
    config = AppConfig(
        pipeline=PipelineConfig(name="test"),
        sources=[SourceConfig(path=Path("dummy.pdf"), doc_id="test")],
        parser=ProviderConfig(provider="unstructured", options={}),
        embedding=ProviderConfig(provider="openai", options={}),
        vector_store=None,
        retrieval=RetrievalConfig(provider="simple", options={"top_k": 3}),
        generation=ProviderConfig(provider="openai", options={}),
    )
    with pytest.raises(ValueError, match="config.vector_store is required"):
        run_rag_batch(input_path=input_path, output_path=output_path, config=config)


def test_run_rag_batch_requires_retrieval_config(tmp_path: Path) -> None:
    """Batch entry point also rejects a missing retrieval."""
    input_path = tmp_path / "q.jsonl"
    input_path.write_text(json.dumps({"question": "Q1"}) + "\n")
    output_path = tmp_path / "out.jsonl"
    config = AppConfig(
        pipeline=PipelineConfig(name="test"),
        sources=[SourceConfig(path=Path("dummy.pdf"), doc_id="test")],
        parser=ProviderConfig(provider="unstructured", options={}),
        embedding=ProviderConfig(provider="openai", options={}),
        vector_store=ProviderConfig(provider="chroma", options={}),
        retrieval=None,
        generation=ProviderConfig(provider="openai", options={}),
    )
    with pytest.raises(ValueError, match="config.retrieval is required"):
        run_rag_batch(input_path=input_path, output_path=output_path, config=config)


def test_run_rag_batch_requires_generation_config(tmp_path: Path) -> None:
    """Batch entry point also rejects a missing generation."""
    input_path = tmp_path / "q.jsonl"
    input_path.write_text(json.dumps({"question": "Q1"}) + "\n")
    output_path = tmp_path / "out.jsonl"
    config = AppConfig(
        pipeline=PipelineConfig(name="test"),
        sources=[SourceConfig(path=Path("dummy.pdf"), doc_id="test")],
        parser=ProviderConfig(provider="unstructured", options={}),
        embedding=ProviderConfig(provider="openai", options={}),
        vector_store=ProviderConfig(provider="chroma", options={}),
        retrieval=RetrievalConfig(provider="simple", options={"top_k": 3}),
        generation=None,
    )
    with pytest.raises(ValueError, match="config.generation is required"):
        run_rag_batch(input_path=input_path, output_path=output_path, config=config)
