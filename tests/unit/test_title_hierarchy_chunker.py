"""Unit tests for :class:`TitleHierarchyChunker`."""

from __future__ import annotations

from typing import Any

from src.core.chunker.title_hierarchy import TitleHierarchyChunker


def _build_element(
    element_type: str,
    text: str,
    element_id: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a normalized element for tests."""
    return {
        "type": element_type,
        "text": text,
        "element_id": element_id,
        "metadata": metadata or {"category_depth": 0},
    }


FINANCIAL_REGEX_LEVELS = [
    r"^\d+\.\s+[A-Z].*",
    r"^\([a-z]\)\s",
]


def test_regex_hierarchy_produces_multi_level_heading_path() -> None:
    """Three-level regex hierarchy emits leaves with ancestor titles inlined."""
    elements = [
        _build_element("Title", "1. ORGANIZATION", "t1"),
        _build_element("Title", "(a) Nature of operations", "t2"),
        _build_element("NarrativeText", "The company operates a data platform.", "n1"),
        _build_element("Title", "(b) Reorganization", "t3"),
        _build_element("NarrativeText", "A reorganization occurred in 2024.", "n2"),
        _build_element("Title", "2. SIGNIFICANT POLICIES", "t4"),
        _build_element("Title", "Basis of presentation", "t5"),
        _build_element("NarrativeText", "Financials are prepared under US GAAP.", "n3"),
    ]

    result = TitleHierarchyChunker().run(
        doc_id="doc",
        elements=elements,
        options={"levels": FINANCIAL_REGEX_LEVELS},
    )

    assert result, "expected at least one chunk"
    assert all(chunk["chunk_strategy"] == "title_hierarchy" for chunk in result)
    # At least some leaves reach the three-level depth
    max_depth = max(len(chunk["heading_path"]) for chunk in result)
    assert max_depth >= 2

    nature = next(chunk for chunk in result if "Nature of operations" in chunk["content"])
    assert nature["heading_path"][:2] == ["1. ORGANIZATION", "(a) Nature of operations"]
    assert "The company operates a data platform." in nature["content"]

    basis = next(chunk for chunk in result if "Basis of presentation" in chunk["content"])
    assert basis["heading_path"][:2] == ["2. SIGNIFICANT POLICIES", "Basis of presentation"]
    assert "Financials are prepared under US GAAP." in basis["content"]


def test_layout_fallback_assigns_titles_when_regex_misses() -> None:
    """Title-typed elements become headings even without regex matches."""
    elements = [
        _build_element("Title", "Executive Summary", "t1"),
        _build_element("NarrativeText", "Highlights of the period.", "n1"),
        _build_element("Title", "Risk Factors", "t2"),
        _build_element("NarrativeText", "Key risks identified this year.", "n2"),
    ]

    result = TitleHierarchyChunker().run(
        doc_id="doc",
        elements=elements,
        options={},
    )

    assert len(result) == 2
    paths = {tuple(chunk["heading_path"]) for chunk in result}
    assert ("Executive Summary",) in paths
    assert ("Risk Factors",) in paths


def test_table_and_image_carry_heading_stack() -> None:
    """Table and Image elements get the ambient heading path stamped on them."""
    elements = [
        _build_element("Title", "1. ORGANIZATION", "t1"),
        _build_element("Title", "(a) Nature of operations", "t2"),
        _build_element(
            "Table",
            "Cash | 100 | 200",
            "tbl1",
            metadata={
                "text_as_html": (
                    "<table><tr><td>Cash</td><td>100</td><td>200</td></tr></table>"
                )
            },
        ),
        _build_element("Image", "Company logo", "img1"),
    ]

    result = TitleHierarchyChunker().run(
        doc_id="doc",
        elements=elements,
        options={"levels": FINANCIAL_REGEX_LEVELS},
    )

    table_chunk = next(chunk for chunk in result if chunk["chunk_type"] == "table")
    assert table_chunk["heading_path"] == ["1. ORGANIZATION", "(a) Nature of operations"]
    assert "Section: 1. ORGANIZATION > (a) Nature of operations" in table_chunk["content"]
    assert table_chunk["table_text_markdown"].startswith("| Cash |")

    image_chunk = next(chunk for chunk in result if chunk["chunk_type"] == "image")
    assert image_chunk["heading_path"] == ["1. ORGANIZATION", "(a) Nature of operations"]
    assert "Image: Company logo" in image_chunk["content"]


def test_hierarchy_depth_cut_groups_subsections() -> None:
    """Setting hierarchy=1 flattens subsections under the level-1 chapter."""
    elements = [
        _build_element("Title", "1. ORGANIZATION", "t1"),
        _build_element("Title", "(a) Nature of operations", "t2"),
        _build_element("NarrativeText", "Para under (a).", "n1"),
        _build_element("Title", "(b) Reorganization", "t3"),
        _build_element("NarrativeText", "Para under (b).", "n2"),
    ]

    result = TitleHierarchyChunker().run(
        doc_id="doc",
        elements=elements,
        options={"levels": FINANCIAL_REGEX_LEVELS, "hierarchy": 1},
    )

    assert len(result) == 1
    chunk = result[0]
    assert chunk["heading_path"] == ["1. ORGANIZATION"]
    assert "(a) Nature of operations" in chunk["content"]
    assert "Para under (a)." in chunk["content"]
    assert "(b) Reorganization" in chunk["content"]
    assert "Para under (b)." in chunk["content"]


def test_include_heading_content_emits_per_heading_chunks() -> None:
    """include_heading_content=True emits a chunk for each heading's own body."""
    elements = [
        _build_element("Title", "1. ORGANIZATION", "t1"),
        _build_element("NarrativeText", "Chapter intro text.", "n0"),
        _build_element("Title", "(a) Nature of operations", "t2"),
        _build_element("NarrativeText", "Sub-section body.", "n1"),
    ]

    result = TitleHierarchyChunker().run(
        doc_id="doc",
        elements=elements,
        options={
            "levels": FINANCIAL_REGEX_LEVELS,
            "include_heading_content": True,
        },
    )

    contents = [chunk["content"] for chunk in result]
    assert any("Chapter intro text." in text for text in contents)
    assert any("Sub-section body." in text for text in contents)
    # Ancestor body should NOT appear inside the sub-section chunk
    sub_chunk = next(chunk for chunk in result if "Sub-section body." in chunk["content"])
    assert "Chapter intro text." not in sub_chunk["content"]


def test_root_chunk_as_heading_prefixes_siblings_and_drops_root() -> None:
    """root_chunk_as_heading prepends root text onto every remaining chunk."""
    elements = [
        _build_element("Title", "Executive Summary", "t1"),
        _build_element("NarrativeText", "Document overview.", "n1"),
        _build_element("Title", "Risk Factors", "t2"),
        _build_element("NarrativeText", "Risks identified.", "n2"),
    ]

    result = TitleHierarchyChunker().run(
        doc_id="doc",
        elements=elements,
        options={"root_chunk_as_heading": True},
    )

    assert len(result) == 1
    chunk = result[0]
    assert chunk["heading_path"] == ["Risk Factors"]
    assert chunk["content"].startswith("Executive Summary")
    assert "Risks identified." in chunk["content"]


def test_empty_input_returns_empty_list() -> None:
    """An empty element list yields no chunks."""
    assert TitleHierarchyChunker().run("doc", [], {}) == []
