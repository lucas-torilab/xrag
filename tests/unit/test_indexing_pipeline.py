from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.config.models import EnrichmentConfig, ProviderConfig
from src.pipelines.indexing import run_indexing_pipeline


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """Index chunks from a flat list JSON file."""
    chunks = [
        {"chunk_id": "c1", "content": "Revenue was $10M"},
        {"chunk_id": "c2", "content": "Expenses were $5M"},
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps(chunks))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1, 0.2], [0.3, 0.4]]
    mock_build_embedding.return_value = mock_embedding

    mock_vs = MagicMock()
    mock_vs.add_chunks.return_value = 2
    mock_build_vector_store.return_value = mock_vs

    result = run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={"model": "test-model"}),
        vector_store_config=ProviderConfig(
            provider="chroma", options={"collection_name": "test_col"}
        ),
    )

    assert result.chunk_count == 2
    assert result.enrichment_steps == []
    assert result.embedding_provider == "openai"
    assert result.vector_store_provider == "chroma"
    assert result.collection_name == "test_col"

    mock_embedding.embed_texts.assert_called_once_with(
        ["Revenue was $10M", "Expenses were $5M"],
        {"model": "test-model"},
    )
    mock_vs.add_chunks.assert_called_once()


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_doc_mapped(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """Index chunks from a doc_id-mapped JSON file."""
    payload = {
        "doc1": [{"chunk_id": "d1c1", "content": "First doc"}],
        "doc2": [{"chunk_id": "d2c1", "content": "Second doc"}],
    }
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps(payload))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1], [0.2]]
    mock_build_embedding.return_value = mock_embedding

    mock_vs = MagicMock()
    mock_vs.add_chunks.return_value = 2
    mock_build_vector_store.return_value = mock_vs

    result = run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={}),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
    )

    assert result.chunk_count == 2


@patch("src.pipelines.indexing.run_enrichment_pipeline")
@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_uses_enriched_content(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    mock_run_enrichment_pipeline: MagicMock,
    tmp_path: Path,
) -> None:
    """Embed content_with_weight when enrichment is enabled."""
    chunks = [{"chunk_id": "c1", "content": "raw content"}]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps(chunks))

    mock_run_enrichment_pipeline.return_value = [
        {
            "chunk_id": "c1",
            "content": "raw content",
            "content_with_weight": "enriched retrieval text",
        }
    ]

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1, 0.2]]
    mock_build_embedding.return_value = mock_embedding

    mock_vs = MagicMock()
    mock_build_vector_store.return_value = mock_vs

    result = run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={}),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
        enrichment_config=EnrichmentConfig(
            pipeline=["table_context"],
            options={"table_context": {"table_context_size": 64}},
        ),
    )

    assert result.enrichment_steps == ["table_context"]
    mock_embedding.embed_texts.assert_called_once_with(["enriched retrieval text"], {})
