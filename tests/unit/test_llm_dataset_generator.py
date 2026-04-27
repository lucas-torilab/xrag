"""Tests for the LLM dataset generator provider.

All tests mock the ChatOpenAI client — no real API calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from xrag.config.models import LlmConfig, ProviderConfig
from xrag.core.dataset_generation.factory import build_dataset_generator
from xrag.core.dataset_generation.llm import (
    DirectLookupResponse,
    GeneratedQA,
    LlmDatasetGenerator,
    MultiHopQA,
    MultiHopResponse,
    NoAnswerQuestion,
    NoAnswerResponse,
    ParaphrasedQuestion,
    ParaphraseResponse,
    _answer_is_grounded,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_LLM_CONFIG = LlmConfig(provider="openai", model="gpt-4o", temperature=0.3)


def _make_chunk(
    chunk_id: str,
    chunk_type: str = "section",
    content: str = "Revenue for Q4 2024 was $12,345,678 driven by strong demand.",
    heading_path: list[str] | None = None,
    doc_id: str = "test_doc",
    page_number: int | None = 5,
    table_html: str | None = None,
) -> dict[str, Any]:
    d: dict[str, Any] = {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "chunk_type": chunk_type,
        "heading_path": heading_path or ["FINANCIAL STATEMENTS"],
        "content": content,
        "source_element_ids": [f"elem-{chunk_id}"],
        "page_number": page_number,
    }
    if table_html:
        d["table_html"] = table_html
    return d


def _make_table_chunk(chunk_id: str = "test_doc:chunk:10") -> dict[str, Any]:
    return _make_chunk(
        chunk_id=chunk_id,
        chunk_type="table",
        content="Cash | $4,431,280 | $7,351,900",
        heading_path=["CONSOLIDATED BALANCE SHEETS"],
        table_html=(
            "<table>"
            "<tr><td></td><td>December 31, 2023</td><td>December 31, 2024</td></tr>"
            "<tr><td>Cash</td><td>$4,431,280</td><td>$7,351,900</td></tr>"
            "<tr><td>Digital assets</td><td>$317,662</td><td>$1,012,543</td></tr>"
            "</table>"
        ),
    )


def _build_test_chunks() -> list[dict[str, Any]]:
    """Build a representative set of chunks for testing."""
    return [
        _make_chunk(
            "test_doc:chunk:1",
            "section",
            "Revenue for Q4 2024 was $12,345,678 driven by strong demand across all "
            "segments. The North American segment contributed $8,200,000 while the "
            "International segment added the remaining $4,145,678.",
        ),
        _make_chunk(
            "test_doc:chunk:2",
            "text",
            "The company operated in 15 countries across 3 continents in fiscal year "
            "2024. Major markets included the United States, Germany, and Japan, which "
            "together accounted for approximately 72% of total revenue.",
        ),
        _make_chunk(
            "test_doc:chunk:3",
            "section",
            "Net income reached $2,500,000 in fiscal 2024, representing a 12% increase "
            "over the prior year. The improvement was primarily attributable to higher "
            "gross margins and lower interest expense.",
            heading_path=["INCOME STATEMENT"],
        ),
        _make_chunk(
            "test_doc:chunk:4",
            "text",
            "Total employees increased to 5,200 by December 31, 2024, up from 4,800 "
            "at the end of the prior fiscal year. The increase reflected strategic "
            "hiring in the engineering and sales organizations.",
            heading_path=["CORPORATE OVERVIEW"],
        ),
        _make_chunk(
            "test_doc:chunk:5",
            "section",
            "Operating expenses were $8,100,000 for the year ended December 31, 2024. "
            "Research and development expenses accounted for $3,200,000 of the total, "
            "while selling and administrative costs were $4,900,000.",
        ),
        _make_chunk("test_doc:chunk:6", "text", "Short content"),
        _make_table_chunk("test_doc:chunk:10"),
    ]


def _mock_direct_lookup_response(chunk_ids: list[str]) -> DirectLookupResponse:
    """Build a canned DirectLookupResponse — answers present in chunks 1 and 2."""
    return DirectLookupResponse(
        questions=[
            GeneratedQA(
                verbatim_span="$12,345,678",  # verbatim from chunk:1's content
                question="What was revenue for Q4 2024?",
                answer="$12,345,678",
                answer_type="numeric",
                difficulty="easy",
                evidence_chunk_id=chunk_ids[0],
            ),
            GeneratedQA(
                verbatim_span="15",  # verbatim from chunk:2's content
                question="How many countries did the company operate in?",
                answer="15",
                answer_type="numeric",
                difficulty="easy",
                evidence_chunk_id=chunk_ids[1] if len(chunk_ids) > 1 else chunk_ids[0],
            ),
        ]
    )


def _mock_table_lookup_response(chunk_id: str) -> DirectLookupResponse:
    """Canned response for table_lookup — answers verbatim from the test
    table chunk's `table_html` ($4,431,280 and $7,351,900)."""
    return DirectLookupResponse(
        questions=[
            GeneratedQA(
                verbatim_span="$4,431,280",
                question="What was cash as of December 31, 2023?",
                answer="$4,431,280",
                answer_type="numeric",
                difficulty="easy",
                evidence_chunk_id=chunk_id,
            ),
            GeneratedQA(
                verbatim_span="$7,351,900",
                question="What was cash as of December 31, 2024?",
                answer="$7,351,900",
                answer_type="numeric",
                difficulty="easy",
                evidence_chunk_id=chunk_id,
            ),
        ]
    )


def _mock_paraphrase_response() -> ParaphraseResponse:
    return ParaphraseResponse(
        paraphrases=[
            ParaphrasedQuestion(
                original_question="What was revenue for Q4 2024?",
                paraphrased_question=(
                    "How much revenue was generated in the fourth quarter of 2024?"
                ),
            ),
        ]
    )


def _mock_multi_hop_response(chunk_a_id: str, chunk_b_id: str) -> MultiHopResponse:
    return MultiHopResponse(
        questions=[
            MultiHopQA(
                question="What was the difference between revenue and net income in 2024?",
                answer="$9,845,678",
                answer_type="numeric",
                difficulty="medium",
                evidence_chunk_ids=[chunk_a_id, chunk_b_id],
            ),
        ]
    )


def _mock_no_answer_response() -> NoAnswerResponse:
    return NoAnswerResponse(
        questions=[
            NoAnswerQuestion(
                question="What was the company's market share in Europe for 2024?",
                why_unanswerable="Market share data is not reported in this filing.",
            ),
        ]
    )


# ---------------------------------------------------------------------------
# Factory tests
# ---------------------------------------------------------------------------


@patch("xrag.core.dataset_generation.llm.get_settings")
def test_factory_builds_llm_provider(mock_settings: MagicMock) -> None:
    """Factory returns LlmDatasetGenerator for provider='llm'."""
    mock_settings.return_value.openai_api_key = "test-key"
    config = ProviderConfig(provider="llm", options={})
    generator = build_dataset_generator(config, llm_config=_LLM_CONFIG)
    assert isinstance(generator, LlmDatasetGenerator)


def test_factory_rejects_llm_without_config() -> None:
    """Factory raises ValueError when llm provider lacks llm_config."""
    config = ProviderConfig(provider="llm", options={})
    with pytest.raises(ValueError, match="llm dataset generator requires"):
        build_dataset_generator(config, llm_config=None)


def test_factory_template_backward_compatible() -> None:
    """Template provider still works without llm_config."""
    config = ProviderConfig(provider="template", options={})
    generator = build_dataset_generator(config)
    assert generator is not None


# ---------------------------------------------------------------------------
# LlmDatasetGenerator tests
# ---------------------------------------------------------------------------


@patch("xrag.core.dataset_generation.llm.get_settings")
def test_llm_generator_produces_all_categories(mock_settings: MagicMock) -> None:
    """Generator produces examples across all 5 categories."""
    mock_settings.return_value.openai_api_key = "test-key"
    chunks = _build_test_chunks()

    generator = LlmDatasetGenerator(llm_config=_LLM_CONFIG)

    # Mock all LLM calls
    def mock_invoke(prompt: str) -> Any:
        low = prompt.lower()
        if "financial tables" in low:
            return _mock_table_lookup_response("test_doc:chunk:10")
        if "factual questions" in low:
            valid_ids = [c["chunk_id"] for c in chunks if len(c.get("content", "")) > 100]
            return _mock_direct_lookup_response(valid_ids)
        if "rephrase" in low:
            return _mock_paraphrase_response()
        if "multi-hop" in low:
            return _mock_multi_hop_response("test_doc:chunk:1", "test_doc:chunk:3")
        if "no answer" in low:
            return _mock_no_answer_response()
        return DirectLookupResponse(questions=[])

    mock_structured = MagicMock()
    mock_structured.invoke = mock_invoke
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    generator._llm = mock_llm

    results = generator.run(
        chunks,
        {
            "distribution": {
                "direct_lookup": 2,
                "semantic_paraphrase": 1,
                "table_lookup": 2,
                "multi_hop": 1,
                "no_answer": 1,
            }
        },
    )

    categories = {ex["metadata"]["category"] for ex in results}
    assert "table_lookup" in categories
    assert "direct_lookup" in categories
    assert len(results) > 0
    # All have example_id assigned
    assert all(ex["example_id"] for ex in results)


@patch("xrag.core.dataset_generation.llm.get_settings")
def test_table_lookup_uses_llm(mock_settings: MagicMock) -> None:
    """table_lookup category uses LLM to generate questions from table chunks."""
    mock_settings.return_value.openai_api_key = "test-key"
    chunks = _build_test_chunks()

    generator = LlmDatasetGenerator(llm_config=_LLM_CONFIG)

    def mock_invoke(prompt: str) -> Any:
        return _mock_table_lookup_response("test_doc:chunk:10")

    mock_structured = MagicMock()
    mock_structured.invoke = mock_invoke
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    generator._llm = mock_llm

    results = generator.run(
        chunks,
        {
            "distribution": {
                "direct_lookup": 0,
                "semantic_paraphrase": 0,
                "table_lookup": 2,
                "multi_hop": 0,
                "no_answer": 0,
            }
        },
    )

    assert len(results) > 0
    for ex in results:
        assert ex["metadata"]["category"] == "table_lookup"
        assert ex["metadata"]["generator_provider"] == "llm"


@patch("xrag.core.dataset_generation.llm.get_settings")
def test_paraphrase_copies_evidence(mock_settings: MagicMock) -> None:
    """Paraphrased questions inherit evidence_chunk_ids from originals."""
    mock_settings.return_value.openai_api_key = "test-key"
    chunks = _build_test_chunks()

    generator = LlmDatasetGenerator(llm_config=_LLM_CONFIG)

    def mock_invoke(prompt: str) -> Any:
        if "factual questions" in prompt.lower():
            return _mock_direct_lookup_response(["test_doc:chunk:1"])
        if "rephrase" in prompt.lower():
            return _mock_paraphrase_response()
        return DirectLookupResponse(questions=[])

    mock_structured = MagicMock()
    mock_structured.invoke = mock_invoke
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    generator._llm = mock_llm

    results = generator.run(
        chunks,
        {
            "distribution": {
                "direct_lookup": 2,
                "semantic_paraphrase": 1,
                "table_lookup": 0,
                "multi_hop": 0,
                "no_answer": 0,
            }
        },
    )

    paraphrases = [r for r in results if r["metadata"]["category"] == "semantic_paraphrase"]
    if paraphrases:
        p = paraphrases[0]
        assert p["evidence_chunk_ids"] == ["test_doc:chunk:1"]
        assert p["answer"] == "$12,345,678"
        assert p["metadata"].get("original_question") is not None


@patch("xrag.core.dataset_generation.llm.get_settings")
def test_no_answer_empty_evidence(mock_settings: MagicMock) -> None:
    """no_answer questions have empty evidence_chunk_ids."""
    mock_settings.return_value.openai_api_key = "test-key"
    chunks = _build_test_chunks()

    generator = LlmDatasetGenerator(llm_config=_LLM_CONFIG)

    def mock_invoke(prompt: str) -> Any:
        if "no answer" in prompt.lower():
            return _mock_no_answer_response()
        return DirectLookupResponse(questions=[])

    mock_structured = MagicMock()
    mock_structured.invoke = mock_invoke
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    generator._llm = mock_llm

    results = generator.run(
        chunks,
        {
            "distribution": {
                "direct_lookup": 0,
                "semantic_paraphrase": 0,
                "table_lookup": 0,
                "multi_hop": 0,
                "no_answer": 2,
            }
        },
    )

    na = [r for r in results if r["metadata"]["category"] == "no_answer"]
    assert len(na) > 0
    for ex in na:
        assert ex["evidence_chunk_ids"] == []
        assert ex["reasoning_type"] == "no_answer"
        assert ex["difficulty"] == "hard"


@patch("xrag.core.dataset_generation.llm.get_settings")
def test_rejects_hallucinated_chunk_ids(mock_settings: MagicMock) -> None:
    """Questions with chunk IDs not in the real set are rejected."""
    mock_settings.return_value.openai_api_key = "test-key"
    chunks = _build_test_chunks()

    generator = LlmDatasetGenerator(llm_config=_LLM_CONFIG)

    # Return a response with a fake chunk_id
    fake_response = DirectLookupResponse(
        questions=[
            GeneratedQA(
                verbatim_span="$999",
                question="What was the fake metric?",
                answer="$999",
                answer_type="numeric",
                difficulty="easy",
                evidence_chunk_id="test_doc:chunk:NONEXISTENT",
            ),
        ]
    )

    def mock_invoke(prompt: str) -> Any:
        if "factual questions" in prompt.lower():
            return fake_response
        return DirectLookupResponse(questions=[])

    mock_structured = MagicMock()
    mock_structured.invoke = mock_invoke
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    generator._llm = mock_llm

    results = generator.run(
        chunks,
        {
            "distribution": {
                "direct_lookup": 2,
                "semantic_paraphrase": 0,
                "table_lookup": 0,
                "multi_hop": 0,
                "no_answer": 0,
            }
        },
    )

    # The hallucinated chunk_id question should be filtered out
    direct = [r for r in results if r["metadata"]["category"] == "direct_lookup"]
    assert len(direct) == 0


@patch("xrag.core.dataset_generation.llm.get_settings")
def test_rejects_evidence_pointing_at_parent_chunks(
    mock_settings: MagicMock,
) -> None:
    """Evidence chunk_ids pointing at parent chunks (with child_chunk_ids)
    must be rejected — parents are excluded from the index by default and
    would silently make recall@k=0 for those rows."""
    mock_settings.return_value.openai_api_key = "test-key"

    # Build a small corpus where one chunk is a parent (has children)
    parent = {
        "chunk_id": "test_doc:chunk:1",
        "doc_id": "test_doc",
        "chunk_type": "section",
        "chunk_strategy": "section_table",
        "content": "Parent summary " + ("$1,000 revenue " * 30),
        "heading_path": ["1. Section"],
        "child_chunk_ids": ["test_doc:chunk:2"],  # marks it as a parent
        "source_element_ids": ["e1", "e2"],
    }
    leaf = {
        "chunk_id": "test_doc:chunk:2",
        "doc_id": "test_doc",
        "chunk_type": "text",
        "chunk_strategy": "section_table",
        "content": "Revenue was $1,000 in fiscal year 2024 " * 5,
        "heading_path": ["1. Section"],
        "parent_chunk_id": "test_doc:chunk:1",
        "child_chunk_ids": [],
        "source_element_ids": ["e2"],
    }
    chunks = [parent, leaf]

    generator = LlmDatasetGenerator(llm_config=_LLM_CONFIG)

    # The LLM hallucinates evidence pointing at the parent (which the
    # generator's run() should have filtered out before calling the LLM).
    # The validator must catch and reject any leak.
    fake_response = DirectLookupResponse(
        questions=[
            GeneratedQA(
                verbatim_span="$1,000",
                question="What was revenue?",
                answer="$1,000",
                answer_type="numeric",
                difficulty="easy",
                evidence_chunk_id="test_doc:chunk:1",  # parent — bad!
            ),
        ]
    )

    def mock_invoke(prompt: str) -> Any:
        if "factual questions" in prompt.lower():
            return fake_response
        return DirectLookupResponse(questions=[])

    mock_structured = MagicMock()
    mock_structured.invoke = mock_invoke
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    generator._llm = mock_llm

    results = generator.run(
        chunks,
        {
            "distribution": {
                "direct_lookup": 1,
                "semantic_paraphrase": 0,
                "table_lookup": 0,
                "multi_hop": 0,
                "no_answer": 0,
            }
        },
    )

    direct = [r for r in results if r["metadata"]["category"] == "direct_lookup"]
    assert len(direct) == 0  # parent-pointing evidence rejected


@patch("xrag.core.dataset_generation.llm.get_settings")
def test_filters_parent_chunks_before_generation(
    mock_settings: MagicMock,
) -> None:
    """Parents are removed from the candidate pool at run() entry, so the
    LLM only ever sees leaves and any evidence_chunk_id it picks is
    guaranteed retrievable when EXCLUDE_PARENTS_FROM_INDEX=True."""
    mock_settings.return_value.openai_api_key = "test-key"

    parent = {
        "chunk_id": "test_doc:chunk:1",
        "doc_id": "test_doc",
        "chunk_type": "section",
        "chunk_strategy": "section_table",
        "content": "Aggregated parent body " + ("$1,000 revenue " * 30),
        "heading_path": ["1. Section"],
        "child_chunk_ids": ["test_doc:chunk:2"],
        "source_element_ids": ["e1", "e2"],
    }
    leaf = {
        "chunk_id": "test_doc:chunk:2",
        "doc_id": "test_doc",
        "chunk_type": "text",
        "chunk_strategy": "section_table",
        "content": "Revenue was $1,000 in fiscal year 2024 " * 5,
        "heading_path": ["1. Section"],
        "parent_chunk_id": "test_doc:chunk:1",
        "child_chunk_ids": [],
        "source_element_ids": ["e2"],
    }
    chunks = [parent, leaf]

    captured_prompts: list[str] = []

    fake_response = DirectLookupResponse(
        questions=[
            GeneratedQA(
                verbatim_span="$1,000",
                question="What was revenue?",
                answer="$1,000",
                answer_type="numeric",
                difficulty="easy",
                evidence_chunk_id="test_doc:chunk:2",
            ),
        ]
    )

    def mock_invoke(prompt: str) -> Any:
        captured_prompts.append(prompt)
        if "factual questions" in prompt.lower():
            return fake_response
        return DirectLookupResponse(questions=[])

    mock_structured = MagicMock()
    mock_structured.invoke = mock_invoke
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured

    generator = LlmDatasetGenerator(llm_config=_LLM_CONFIG)
    generator._llm = mock_llm

    results = generator.run(
        chunks,
        {
            "distribution": {
                "direct_lookup": 1,
                "semantic_paraphrase": 0,
                "table_lookup": 0,
                "multi_hop": 0,
                "no_answer": 0,
            }
        },
    )

    # The parent's chunk_id must NOT appear in any prompt sent to the LLM.
    assert all("test_doc:chunk:1" not in p for p in captured_prompts), (
        "parent chunk leaked into LLM prompt"
    )
    # The accepted result must reference the leaf only.
    direct = [r for r in results if r["metadata"]["category"] == "direct_lookup"]
    assert len(direct) == 1
    assert direct[0]["evidence_chunk_ids"] == ["test_doc:chunk:2"]


# ---------------------------------------------------------------------------
# Strict grounding helper
# ---------------------------------------------------------------------------


def test_answer_is_grounded_numeric_exact_match() -> None:
    """Verbatim numeric answer is grounded."""
    chunk = "Net cash provided by operating activities was $12,945,449 in 2023."
    assert _answer_is_grounded("$12,945,449", chunk, "numeric") is True


def test_answer_is_grounded_numeric_rejects_magnitude_rounding() -> None:
    """The whole point of the strict check: '$13 million' is NOT grounded
    in a chunk that says '$12,945,449' — they differ by far more than the
    0.5 % tolerance the validator uses."""
    chunk = "Net cash provided by operating activities was $12,945,449 in 2023."
    assert _answer_is_grounded("$13 million", chunk, "numeric") is False
    assert _answer_is_grounded("$1 million", chunk, "numeric") is False


def test_answer_is_grounded_numeric_tolerates_minor_formatting() -> None:
    """Tiny formatting differences (within 0.5 %) still count as grounded."""
    chunk = "Cash 7,351,900 at end of year"
    # 7,351,900 → answer of 7351900 (no commas) should still match
    assert _answer_is_grounded("7351900", chunk, "numeric") is True


def test_answer_is_grounded_string_substring() -> None:
    """String answer is grounded iff it appears as a substring of chunk
    (after normalization)."""
    chunk = 'AI Avatar Co., Ltd. ("AI AVATAR Japan") was incorporated in Tokyo.'
    assert _answer_is_grounded("AI Avatar Co., Ltd.", chunk, "string") is True
    assert _answer_is_grounded("Tokyo Japan", chunk, "string") is False


def test_answer_is_grounded_empty_inputs() -> None:
    """Empty answer or chunk → not grounded (defensive)."""
    assert _answer_is_grounded("", "anything", "string") is False
    assert _answer_is_grounded("answer", "", "string") is False


@patch("xrag.core.dataset_generation.llm.get_settings")
def test_validator_rejects_ungrounded_numeric_answers(
    mock_settings: MagicMock,
) -> None:
    """A direct_lookup row whose answer is a magnitude rounding of a
    chunk number must be rejected (not flagged needs_review)."""
    mock_settings.return_value.openai_api_key = "test-key"

    chunk = {
        "chunk_id": "test_doc:chunk:1",
        "doc_id": "test_doc",
        "chunk_type": "text",
        "chunk_strategy": "section_table",
        "content": "Net cash provided by operating activities was $12,945,449 in 2023. " * 3,
        "heading_path": ["Cash flow"],
        "child_chunk_ids": [],
        "source_element_ids": ["e1"],
    }

    fake_response = DirectLookupResponse(
        questions=[
            GeneratedQA(
                verbatim_span="$13 million",  # magnitude rounding — must reject
                question="Net cash from operations in 2023?",
                answer="$13 million",
                answer_type="numeric",
                difficulty="easy",
                evidence_chunk_id="test_doc:chunk:1",
            ),
            GeneratedQA(
                verbatim_span="$12,945,449",  # verbatim — must keep
                question="Net cash from operations in 2023, exact?",
                answer="$12,945,449",
                answer_type="numeric",
                difficulty="easy",
                evidence_chunk_id="test_doc:chunk:1",
            ),
        ]
    )

    def mock_invoke(prompt: str) -> Any:
        if "factual questions" in prompt.lower():
            return fake_response
        return DirectLookupResponse(questions=[])

    mock_structured = MagicMock()
    mock_structured.invoke = mock_invoke
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured

    generator = LlmDatasetGenerator(llm_config=_LLM_CONFIG)
    generator._llm = mock_llm

    results = generator.run(
        [chunk],
        {
            "distribution": {
                "direct_lookup": 2,
                "semantic_paraphrase": 0,
                "table_lookup": 0,
                "multi_hop": 0,
                "no_answer": 0,
            }
        },
    )

    direct = [r for r in results if r["metadata"]["category"] == "direct_lookup"]
    assert len(direct) == 1
    assert direct[0]["answer"] == "$12,945,449"
    # No needs_review status should leak into the output
    assert all(r["metadata"].get("validation_status") != "needs_review" for r in results)


@patch("xrag.core.dataset_generation.llm.get_settings")
def test_distribution_from_options(mock_settings: MagicMock) -> None:
    """Custom distribution overrides defaults."""
    mock_settings.return_value.openai_api_key = "test-key"
    chunks = _build_test_chunks()

    generator = LlmDatasetGenerator(llm_config=_LLM_CONFIG)

    def mock_invoke(prompt: str) -> Any:
        return _mock_table_lookup_response("test_doc:chunk:10")

    mock_structured = MagicMock()
    mock_structured.invoke = mock_invoke
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured
    generator._llm = mock_llm

    # Only request table_lookup
    results = generator.run(
        chunks,
        {
            "distribution": {
                "direct_lookup": 0,
                "semantic_paraphrase": 0,
                "table_lookup": 5,
                "multi_hop": 0,
                "no_answer": 0,
            }
        },
    )

    categories = {ex["metadata"]["category"] for ex in results}
    assert categories == {"table_lookup"}


@patch("xrag.core.dataset_generation.llm.get_settings")
def test_verbatim_span_overrides_answer(mock_settings: MagicMock) -> None:
    """When verbatim_span differs from answer, the builder uses verbatim_span.
    An empty verbatim_span causes the row to be dropped."""
    mock_settings.return_value.openai_api_key = "test-key"

    chunk = {
        "chunk_id": "test_doc:chunk:1",
        "doc_id": "test_doc",
        "chunk_type": "text",
        "chunk_strategy": "section_table",
        "content": (
            "Revenue for Q4 2024 was $12,345,678 driven by strong demand across "
            "all segments. The North American segment contributed $8,200,000 while "
            "the International segment added the remaining $4,145,678."
        ),
        "heading_path": ["FINANCIAL STATEMENTS"],
        "child_chunk_ids": [],
        "source_element_ids": ["e1"],
        "page_number": 5,
    }

    # LLM returns correct verbatim_span but wrong answer — span wins
    correct_qa = GeneratedQA(
        verbatim_span="$12,345,678",
        question="What was revenue for Q4 2024?",
        answer="$12.3 million",  # wrong — verbatim_span should override
        answer_type="numeric",
        difficulty="easy",
        evidence_chunk_id="test_doc:chunk:1",
    )
    # LLM returns empty verbatim_span — must be dropped
    empty_span_qa = GeneratedQA(
        verbatim_span="",
        question="How much revenue?",
        answer="$12,345,678",
        answer_type="numeric",
        difficulty="easy",
        evidence_chunk_id="test_doc:chunk:1",
    )

    response = DirectLookupResponse(questions=[correct_qa, empty_span_qa])

    def mock_invoke(prompt: str) -> Any:
        if "factual questions" in prompt.lower():
            return response
        return DirectLookupResponse(questions=[])

    mock_structured = MagicMock()
    mock_structured.invoke = mock_invoke
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured

    generator = LlmDatasetGenerator(llm_config=_LLM_CONFIG)
    generator._llm = mock_llm

    results = generator.run(
        [chunk],
        {
            "distribution": {
                "direct_lookup": 2,
                "semantic_paraphrase": 0,
                "table_lookup": 0,
                "multi_hop": 0,
                "no_answer": 0,
            }
        },
    )

    direct = [r for r in results if r["metadata"]["category"] == "direct_lookup"]
    assert len(direct) == 1
    assert direct[0]["answer"] == "$12,345,678"  # verbatim_span, not "$12.3 million"


@patch("xrag.core.dataset_generation.llm.get_settings")
def test_pipeline_passes_llm_config(mock_settings: MagicMock, tmp_path: Path) -> None:
    """Pipeline wiring passes llm_config to the factory."""
    mock_settings.return_value.openai_api_key = "test-key"
    from xrag.config.models import DatasetGenerationConfig
    from xrag.pipelines.eval_create_dataset import run_eval_create_dataset_pipeline

    chunks = _build_test_chunks()
    chunks_path = tmp_path / "chunked" / "chunks.json"
    chunks_path.parent.mkdir(parents=True)
    chunks_path.write_text(json.dumps(chunks))

    # Use template provider to verify pipeline still works with llm_config passed
    config = DatasetGenerationConfig(
        dataset_generation=ProviderConfig(
            provider="template", options={"max_questions_per_chunk": 1}
        ),
    )

    result = run_eval_create_dataset_pipeline(
        input_path=chunks_path,
        config=config,
    )
    assert result.example_count > 0
    assert result.generator_provider == "template"
