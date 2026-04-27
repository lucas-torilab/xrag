"""Unit tests for to_scored_chunk — payload→ScoredChunk mapping."""

from __future__ import annotations

from xrag.client.resources._chunk_convert import to_scored_chunk


def test_reads_content_key_used_by_qdrant_payloads() -> None:
    """Qdrant ingest writes 'content' — to_scored_chunk must read it.

    Regression: prior version read 'text' only and produced empty
    ScoredChunk.text for every retrieval result.
    """
    sc = to_scored_chunk(
        {"chunk_id": "c1", "document_id": "d1", "content": "hello world", "score": 0.42}
    )
    assert sc.text == "hello world"
    assert sc.chunk_id == "c1"
    assert sc.document_id == "d1"
    assert sc.score == 0.42


def test_text_key_still_accepted_as_fallback() -> None:
    """If a provider already uses the public-facing 'text' key, accept it."""
    sc = to_scored_chunk({"chunk_id": "c1", "text": "via text key", "score": 0.1})
    assert sc.text == "via text key"


def test_content_takes_precedence_over_text() -> None:
    """When both are present, prefer 'content' (matches storage layer)."""
    sc = to_scored_chunk(
        {"chunk_id": "c1", "content": "from content", "text": "from text", "score": 0.0}
    )
    assert sc.text == "from content"


def test_missing_text_keys_yields_empty_string() -> None:
    sc = to_scored_chunk({"chunk_id": "c1", "score": 0.1})
    assert sc.text == ""


def test_unknown_score_type_falls_back_to_hybrid() -> None:
    sc = to_scored_chunk({"chunk_id": "c1", "content": "x", "score": 0.5, "score_type": "bogus"})
    assert sc.score_type == "hybrid"


def test_metadata_carries_through_sibling_fields() -> None:
    sc = to_scored_chunk(
        {
            "chunk_id": "c1",
            "content": "x",
            "score": 0.5,
            "section_title": "Intro",
            "page_start": 1,
        }
    )
    assert sc.metadata["section_title"] == "Intro"
    assert sc.metadata["page_start"] == 1
