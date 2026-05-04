from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from xrag.config.models import IndexingConfig, ProviderConfig
from xrag.pipelines.indexing import run_indexing_pipeline


def test_run_indexing_pipeline_rejects_legacy_chunks_file(tmp_path: Path) -> None:
    """Indexing rejects legacy multi-doc dict chunks.json with a typed error."""
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(
        json.dumps({"f1-doc": [{"chunk_id": "f1:1", "doc_id": "f1-doc", "content": "x"}]})
    )
    with pytest.raises(ValueError, match="legacy"):
        run_indexing_pipeline(
            input_path=chunks_path,
            embedding_config=ProviderConfig(provider="openai", options={}),
            vector_store_config=ProviderConfig(provider="chroma", options={}),
        )


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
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
    chunks_path.write_text(json.dumps({"schema_version": "1", "chunks": chunks}))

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
    assert result.embedding_provider == "openai"
    assert result.vector_store_provider == "chroma"
    assert result.collection_name == "test_col"

    mock_embedding.embed_texts.assert_called_once_with(
        ["Revenue was $10M", "Expenses were $5M"],
        {"model": "test-model"},
    )
    mock_vs.add_chunks.assert_called_once()


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_reads_canonical_envelope(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """Index chunks from the canonical public chunks.json envelope."""
    payload = {
        "schema_version": "1",
        "chunks": [
            {
                "id": "c1",
                "doc_id": "doc_1",
                "text": "Revenue was $10M",
                "metadata": {},
                "parent_id": None,
                "child_ids": [],
                "chunk_type": "text",
            },
            {
                "id": "c2",
                "doc_id": "doc_1",
                "text": "Expenses were $5M",
                "metadata": {},
                "parent_id": None,
                "child_ids": [],
                "chunk_type": "text",
            },
        ],
    }
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps(payload))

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
    mock_embedding.embed_texts.assert_called_once_with(
        ["Revenue was $10M", "Expenses were $5M"],
        {"model": "test-model"},
    )


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_two_doc_envelope(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """Index chunks spanning multiple doc_ids in a single V2 envelope."""
    payload = {
        "schema_version": "1",
        "chunks": [
            {"chunk_id": "d1c1", "doc_id": "doc1", "content": "First doc"},
            {"chunk_id": "d2c1", "doc_id": "doc2", "content": "Second doc"},
        ],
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


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_uses_pre_enriched_content(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """Indexing embeds ``content_with_weight`` when chunk_prepare wrote it.

    Enrichment runs in chunk_prepare now, so indexing reads the field
    straight off the chunk and never invokes the enrichment pipeline.
    """
    chunks = [
        {
            "chunk_id": "c1",
            "content": "raw content",
            "content_with_weight": "enriched retrieval text",
        }
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps({"schema_version": "1", "chunks": chunks}))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1, 0.2]]
    mock_build_embedding.return_value = mock_embedding

    mock_vs = MagicMock()
    mock_build_vector_store.return_value = mock_vs

    run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={}),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
    )

    mock_embedding.embed_texts.assert_called_once_with(["enriched retrieval text"], {})


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_skips_parents_when_enabled(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """With IndexingConfig.exclude_parents_from_index=True, chunks with
    child_chunk_ids are skipped."""
    chunks = [
        {"chunk_id": "p1", "content": "Section heading", "child_chunk_ids": ["c1"]},
        {"chunk_id": "c1", "content": "Revenue was $10M"},
        {"chunk_id": "l1", "content": "Expenses were $5M"},
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps({"schema_version": "1", "chunks": chunks}))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1], [0.2]]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    result = run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={}),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
        indexing_config=IndexingConfig(exclude_parents_from_index=True),
    )

    assert result.chunk_count == 2  # parent excluded
    embed_args = mock_embedding.embed_texts.call_args[0][0]
    assert embed_args == ["Revenue was $10M", "Expenses were $5M"]


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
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
    chunks_path.write_text(json.dumps({"schema_version": "1", "chunks": chunks}))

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


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_includes_parents_when_config_false(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """Opt-out path: IndexingConfig.exclude_parents_from_index=False
    re-includes parents."""
    chunks = [
        {"chunk_id": "p1", "content": "Parent summary", "child_chunk_ids": ["c1"]},
        {"chunk_id": "c1", "content": "Child content"},
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps({"schema_version": "1", "chunks": chunks}))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1], [0.2]]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    result = run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={}),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
        indexing_config=IndexingConfig(exclude_parents_from_index=False),
    )
    assert result.chunk_count == 2  # parent included again
    embed_args = mock_embedding.embed_texts.call_args[0][0]
    assert embed_args == ["Parent summary", "Child content"]


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_drops_short_section_leaves(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """Section-type leaves shorter than min_section_body_chars are dropped.
    Heading-only ('10. TAXATION') and parser-misclassified cover-page lines
    ('Registration No. 333-') are noise — their text is already in the
    heading_path of meaningful downstream content."""
    chunks = [
        {"chunk_id": "h1", "chunk_type": "section", "content": "10. TAXATION"},
        {"chunk_id": "h2", "chunk_type": "section", "content": "Registration No. 333-"},
        {
            "chunk_id": "t1",
            "chunk_type": "text",
            "content": "Income tax for FY2024 was $2,500,000 across both jurisdictions.",
        },
        {
            "chunk_id": "tiny_text",
            "chunk_type": "text",
            "content": "Hi",
        },  # NOT dropped — only sections are short-filtered
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps({"schema_version": "1", "chunks": chunks}))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1], [0.2]]
    mock_build_embedding.return_value = mock_embedding
    mock_build_vector_store.return_value = MagicMock()

    result = run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={}),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
        indexing_config=IndexingConfig(min_section_body_chars=30),
    )

    assert result.chunk_count == 2  # h1, h2 dropped; t1 + tiny_text kept
    embed_args = mock_embedding.embed_texts.call_args[0][0]
    assert "Income tax for FY2024" in embed_args[0]
    assert embed_args[1] == "Hi"


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_merges_continuation_sections(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """Sections suffixed with '(cont.)' or '(continued)' get their
    children re-parented onto the original section, and the duplicate
    parent is dropped."""
    chunks = [
        {
            "chunk_id": "p1",
            "chunk_type": "section",
            "content": "1. ORGANIZATION ........................................",
            "heading_path": ["1. ORGANIZATION"],
            "child_chunk_ids": ["c1", "c2"],
        },
        {
            "chunk_id": "c1",
            "chunk_type": "text",
            "content": "Founded in 2018, headquartered in Tokyo, Japan and Singapore.",
            "parent_chunk_id": "p1",
        },
        {
            "chunk_id": "c2",
            "chunk_type": "text",
            "content": "The Company operates through three primary subsidiaries worldwide.",
            "parent_chunk_id": "p1",
        },
        {
            "chunk_id": "p2",
            "chunk_type": "section",
            "content": "1. ORGANIZATION (cont.) ..................................",
            "heading_path": ["1. ORGANIZATION (cont.)"],
            "child_chunk_ids": ["c3"],
        },
        {
            "chunk_id": "c3",
            "chunk_type": "text",
            "content": "Additional subsidiaries acquired during 2023 fiscal year ended.",
            "parent_chunk_id": "p2",
        },
    ]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps({"schema_version": "1", "chunks": chunks}))

    mock_embedding = MagicMock()
    mock_embedding.embed_texts.return_value = [[0.1], [0.2], [0.3]]
    mock_build_embedding.return_value = mock_embedding

    captured_chunks = {}

    def capture(chunks, embeddings, options):
        captured_chunks["all"] = list(chunks)

    mock_vs = MagicMock()
    mock_vs.add_chunks.side_effect = capture
    mock_build_vector_store.return_value = mock_vs

    result = run_indexing_pipeline(
        input_path=chunks_path,
        embedding_config=ProviderConfig(provider="openai", options={}),
        vector_store_config=ProviderConfig(provider="chroma", options={}),
        indexing_config=IndexingConfig(merge_continuation_sections=True),
    )

    # All 3 leaves are kept (parent + cont parent dropped by parent-exclusion)
    assert result.chunk_count == 3
    indexed = captured_chunks["all"]
    by_id = {c["chunk_id"]: c for c in indexed}
    # c3 was re-parented from p2 onto p1
    assert by_id["c3"]["parent_chunk_id"] == "p1"


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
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
    chunks_path.write_text(json.dumps({"schema_version": "1", "chunks": chunks}))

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


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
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
    chunks_path.write_text(json.dumps({"schema_version": "1", "chunks": chunks}))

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


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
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
    chunks_path.write_text(json.dumps({"schema_version": "1", "chunks": chunks}))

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


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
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
    chunks_path.write_text(json.dumps({"schema_version": "1", "chunks": chunks}))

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
    assert all(chunk["embedding_model"] == "text-embedding-3-small" for chunk in stored_chunks)


@patch("xrag.pipelines.indexing.build_vector_store")
@patch("xrag.pipelines.indexing.build_embedding")
def test_run_indexing_pipeline_embedding_model_falls_back_to_provider(
    mock_build_embedding: MagicMock,
    mock_build_vector_store: MagicMock,
    tmp_path: Path,
) -> None:
    """When ``options.model`` is missing, the provider name is used as the tag."""
    chunks = [{"chunk_id": "c1", "content": "only"}]
    chunks_path = tmp_path / "chunks.json"
    chunks_path.write_text(json.dumps({"schema_version": "1", "chunks": chunks}))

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
