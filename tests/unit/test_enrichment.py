from __future__ import annotations

from xrag.config.models import EnrichmentConfig
from xrag.config.settings import Settings
from xrag.core.enrichment.factory import build_enricher
from xrag.core.enrichment.pipeline import run_enrichment_pipeline


def test_build_enricher_rejects_unknown_step() -> None:
    """Reject unsupported enrichment step names."""
    try:
        build_enricher("unknown", settings=Settings())
    except ValueError as exc:
        assert "unsupported enrichment step" in str(exc)
        return
    raise AssertionError("expected ValueError")


def test_run_enrichment_pipeline_applies_ragflow_fields(monkeypatch) -> None:
    """Populate RAGFlow-compatible keyword/question fields and table context."""
    monkeypatch.setattr(
        "xrag.core.enrichment.llm.OpenAIEnrichmentClient.__init__",
        lambda self, *, settings, model, temperature=0.2: None,
    )
    monkeypatch.setattr(
        "xrag.core.enrichment.llm.OpenAIEnrichmentClient.keyword_extraction",
        lambda self, content, topn: "cash, balance sheet, current assets",
    )
    monkeypatch.setattr(
        "xrag.core.enrichment.llm.OpenAIEnrichmentClient.question_proposal",
        lambda self, content, topn: "What was cash?\nWhat changed in current assets?",
    )

    chunks = [
        {
            "chunk_id": "c1",
            "chunk_type": "text",
            "heading_path": ["CONSOLIDATED BALANCE SHEETS"],
            "content": "December 31, 2023 and 2024 balance sheet context.",
        },
        {
            "chunk_id": "c2",
            "chunk_type": "table",
            "heading_path": ["CONSOLIDATED BALANCE SHEETS"],
            "content": "Cash 4,431,280 7,351,900",
            "table_text": "Cash | 4,431,280 | 7,351,900",
        },
        {
            "chunk_id": "c3",
            "chunk_type": "text",
            "heading_path": ["CONSOLIDATED BALANCE SHEETS"],
            "content": "Additional liabilities and equity context.",
        },
    ]
    config = EnrichmentConfig(
        pipeline=["table_context", "auto_keywords", "auto_questions"],
        options={
            "table_context": {"table_context_size": 50},
            "auto_keywords": {"topn": 3},
            "auto_questions": {"topn": 2},
        },
    )

    enriched = run_enrichment_pipeline(chunks, config, settings=Settings())
    table_chunk = enriched[1]

    assert table_chunk["pre_text"] == "December 31, 2023 and 2024 balance sheet context."
    assert table_chunk["post_text"] == "Additional liabilities and equity context."
    assert "Section: CONSOLIDATED BALANCE SHEETS" in table_chunk["content_with_weight"]
    assert table_chunk["important_kwd"] == ["cash", "balance sheet", "current assets"]
    assert table_chunk["important_tks"] == "cash balance sheet current assets"
    assert table_chunk["question_kwd"] == [
        "What was cash?",
        "What changed in current assets?",
    ]
    assert table_chunk["question_tks"] == "what was cash what changed in current assets"


def test_run_enrichment_pipeline_emits_progress_events(monkeypatch) -> None:
    """Emit step and chunk progress events through the pipeline callback."""
    monkeypatch.setattr(
        "xrag.core.enrichment.llm.OpenAIEnrichmentClient.__init__",
        lambda self, *, settings, model, temperature=0.2: None,
    )
    monkeypatch.setattr(
        "xrag.core.enrichment.llm.OpenAIEnrichmentClient.keyword_extraction",
        lambda self, content, topn: "cash, revenue",
    )

    chunks = [
        {"chunk_id": "c1", "chunk_type": "text", "content": "Cash increased."},
        {"chunk_id": "c2", "chunk_type": "text", "content": "Revenue increased."},
    ]
    events: list[dict[str, object]] = []

    run_enrichment_pipeline(
        chunks,
        EnrichmentConfig(
            pipeline=["auto_keywords"],
            options={"auto_keywords": {"topn": 2, "progress_every": 1}},
        ),
        progress_callback=events.append,
        settings=Settings(),
    )

    assert events[0]["event"] == "step_start"
    assert events[0]["step_name"] == "auto_keywords"
    assert any(event["event"] == "step_progress" for event in events)
    assert events[-1]["event"] == "step_end"
