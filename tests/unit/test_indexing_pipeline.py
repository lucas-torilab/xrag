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


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_skips_parents_when_enabled(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """With EXCLUDE_PARENTS_FROM_INDEX=true, chunks with child_chunk_ids are skipped."""
    from src.config import settings as settings_module

    monkeypatch.setenv("EXCLUDE_PARENTS_FROM_INDEX", "true")
    settings_module.get_settings.cache_clear()  # reload with env override

    chunks = [
        {"chunk_id": "p1", "content": "Section heading", "child_chunk_ids": ["c1"]},
        {"chunk_id": "c1", "content": "Revenue was $10M"},
        {"chunk_id": "l1", "content": "Expenses were $5M"},
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps(chunks))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1], [0.2]]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    try:
        result = run_indexing_pipeline(
            input_path=chunks_path,
            embedding_config=ProviderConfig(provider="openai", options={}),
            vector_store_config=ProviderConfig(provider="chroma", options={}),
        )

        assert result.chunk_count == 2  # parent excluded
        embed_args = mock_embedding.embed_texts.call_args[0][0]
        assert embed_args == ["Revenue was $10M", "Expenses were $5M"]
    finally:
        settings_module.get_settings.cache_clear()


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_excludes_parents_by_default(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """Default is now exclude_parents_from_index=True — parents are skipped."""
    chunks = [
        {"chunk_id": "p1", "content": "Parent summary", "child_chunk_ids": ["c1"]},
        {"chunk_id": "c1", "content": "Child content"},
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps(chunks))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1]]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    result = run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={}),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
    )

    assert result.chunk_count == 1  # parent excluded
    embed_args = mock_embedding.embed_texts.call_args[0][0]
    assert embed_args == ["Child content"]


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_includes_parents_when_env_false(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
    monkeypatch,
) -> None:
    """Opt-out path: EXCLUDE_PARENTS_FROM_INDEX=false re-includes parents."""
    from src.config import settings as settings_module

    monkeypatch.setenv("EXCLUDE_PARENTS_FROM_INDEX", "false")
    settings_module.get_settings.cache_clear()

    chunks = [
        {"chunk_id": "p1", "content": "Parent summary", "child_chunk_ids": ["c1"]},
        {"chunk_id": "c1", "content": "Child content"},
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps(chunks))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1], [0.2]]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    try:
        result = run_indexing_pipeline(
            input_path=chunks_path,
            embedding_config=ProviderConfig(provider="openai", options={}),
            vector_store_config=ProviderConfig(provider="chroma", options={}),
        )
        assert result.chunk_count == 2  # parent included again
        embed_args = mock_embedding.embed_texts.call_args[0][0]
        assert embed_args == ["Parent summary", "Child content"]
    finally:
        settings_module.get_settings.cache_clear()


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_uses_chunker_content_as_is(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """Heading prepend was reverted — chunker's ``content`` is embedded as-is.

    The chunker already embeds heading context where useful (section_table's
    section chunks include ``' > '.join(heading_path)`` at the top). Prepending
    again in the indexing pipeline diluted short chunks and hurt multi_hop
    faithfulness on benchmarks.
    """
    chunks = [
        {
            "chunk_id": "c1",
            "content": "Revenue was $10M",
            "heading_path": ["Financial Results", "Q4 2024"],
        },
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps(chunks))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1]]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={}),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
    )

    embed_args = mock_embedding.embed_texts.call_args[0][0]
    assert embed_args == ["Revenue was $10M"]  # unchanged content


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_tables_embed_wrapped_content(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """Table chunks embed their wrapped ``content`` (Pre-/Post-context helps
    retrieval).

    Tested alternative: embedding only ``table_text`` (clean cells).
    That regressed multi_hop faithfulness on benchmarks — Pre-/Post-context
    gives the embedding useful surrounding narrative that aids retrieval.
    """
    wrapped = (
        "Section: CONSOLIDATED BALANCE SHEETS\n\n"
        "Pre-context: narrative\n\n"
        "Table:\nCash 100 200\n\nPost-context: more"
    )
    chunks = [
        {
            "chunk_id": "t1",
            "chunk_type": "table",
            "content": wrapped,
            "table_text": "Cash 100 200",
            "heading_path": ["CONSOLIDATED BALANCE SHEETS"],
        },
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps(chunks))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1]]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={}),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
    )

    embed_args = mock_embedding.embed_texts.call_args[0][0]
    assert embed_args == [wrapped]


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_question_kwd_replaces_content(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """When question_kwd is set, joined questions replace content for embedding."""
    chunks = [
        {
            "chunk_id": "c1",
            "content": "Revenue was $10M in Q4 2024",
            "heading_path": ["Results"],
            "question_kwd": ["What was Q4 revenue?", "How much did we earn in Q4?"],
        },
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps(chunks))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1]]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={}),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
    )

    embed_args = mock_embedding.embed_texts.call_args[0][0]
    assert embed_args == ["What was Q4 revenue?\nHow much did we earn in Q4?"]


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_stamps_embedding_model(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """Gap 2b: every chunk passed to the vector store carries embedding_model."""
    chunks = [
        {"chunk_id": "c1", "content": "one"},
        {"chunk_id": "c2", "content": "two"},
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps(chunks))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1], [0.2]]
    mock_build_embedding.return_value = mock_embedding

    mock_vs = MagicMock()
    mock_vs.add_chunks.return_value = 2
    mock_build_vector_store.return_value = mock_vs

    run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(
            provider="openai", options={"model": "text-embedding-3-small"}
        ),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
    )

    stored_chunks = mock_vs.add_chunks.call_args[0][0]
    assert all(
        chunk["embedding_model"] == "text-embedding-3-small" for chunk in stored_chunks
    )


@patch("src.pipelines.indexing.build_vector_store")
@patch("src.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_embedding_model_falls_back_to_provider(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """When ``options.model`` is missing, the provider name is used as the tag."""
    chunks = [{"chunk_id": "c1", "content": "only"}]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps(chunks))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1]]
    mock_build_embedding.return_value = mock_embedding
    mock_vs = MagicMock()
    mock_build_vector_store.return_value = mock_vs

    run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={}),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
    )

    stored_chunks = mock_vs.add_chunks.call_args[0][0]
    assert stored_chunks[0]["embedding_model"] == "openai"
