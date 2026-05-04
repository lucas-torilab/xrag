from __future__ import annotations

import pytest

from xrag.config.models import EnrichmentConfig
from xrag.config.settings import Settings
from xrag.core.enrichment.auto_keywords import AutoKeywordsEnricher
from xrag.core.enrichment.auto_questions import AutoQuestionsEnricher
from xrag.core.enrichment.common import load_cache
from xrag.core.enrichment.factory import build_enricher
from xrag.core.enrichment.pipeline import run_enrichment_pipeline
from xrag.core.enrichment.table_context import TableContextEnricher
from xrag.core.enrichment.table_summary import TableSummaryEnricher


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
        "xrag.core.enrichment.llm.OpenAIEnrichmentClient.keyword_extraction_batch",
        lambda self, inputs, *, max_concurrency: (
            (idx, "cash, balance sheet, current assets") for idx, _ in enumerate(inputs)
        ),
    )
    monkeypatch.setattr(
        "xrag.core.enrichment.llm.OpenAIEnrichmentClient.question_proposal_batch",
        lambda self, inputs, *, max_concurrency: (
            (idx, "What was cash?\nWhat changed in current assets?") for idx, _ in enumerate(inputs)
        ),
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
        "xrag.core.enrichment.llm.OpenAIEnrichmentClient.keyword_extraction_batch",
        lambda self, inputs, *, max_concurrency: (
            (idx, "cash, revenue") for idx, _ in enumerate(inputs)
        ),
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


class TestEnrichmentConcurrency:
    """Per-step max_concurrency in LLM-bound enrichers (issue #38)."""

    # ─── shared helpers ────────────────────────────────────────────────────────

    @staticmethod
    def _patch_client_init(monkeypatch) -> None:
        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.__init__",
            lambda self, *, settings, model, temperature=0.2: None,
        )

    @staticmethod
    def _text_chunk(idx: int, content: str = "") -> dict:
        return {
            "chunk_id": f"c{idx}",
            "chunk_type": "text",
            "content": content or f"Chunk {idx} content.",
        }

    @staticmethod
    def _table_chunk(idx: int) -> dict:
        return {
            "chunk_id": f"t{idx}",
            "chunk_type": "table",
            "heading_path": ["SECTION"],
            "table_text": f"Row {idx} | 100 | 200",
        }

    # ─── AutoKeywordsEnricher ─────────────────────────────────────────────────

    def test_auto_keywords_default_max_concurrency(self, monkeypatch) -> None:
        """Omitting max_concurrency passes 1 to keyword_extraction_batch."""
        self._patch_client_init(monkeypatch)
        captured: list[int] = []

        def fake_batch(self, inputs, *, max_concurrency):
            captured.append(max_concurrency)
            for idx, _ in enumerate(inputs):
                yield (idx, "cash, revenue")

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.keyword_extraction_batch",
            fake_batch,
        )
        chunks = [self._text_chunk(0, "Cash increased.")]
        AutoKeywordsEnricher(settings=Settings()).enrich(chunks, {}, {})

        assert captured == [1]
        assert chunks[0]["important_kwd"] == ["cash", "revenue"]

    def test_auto_keywords_custom_max_concurrency(self, monkeypatch) -> None:
        """Explicit max_concurrency=4 is forwarded to keyword_extraction_batch."""
        self._patch_client_init(monkeypatch)
        captured: list[int] = []

        def fake_batch(self, inputs, *, max_concurrency):
            captured.append(max_concurrency)
            for idx, _ in enumerate(inputs):
                yield (idx, "cash")

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.keyword_extraction_batch",
            fake_batch,
        )
        AutoKeywordsEnricher(settings=Settings()).enrich(
            [self._text_chunk(0)], {"max_concurrency": 4}, {}
        )

        assert captured == [4]

    def test_auto_keywords_out_of_order_completion(self, monkeypatch) -> None:
        """Results yielded in reversed idx order are written to the correct chunks."""
        self._patch_client_init(monkeypatch)

        def fake_batch_reversed(self, inputs, *, max_concurrency):
            pairs = [(idx, f"kw_{idx}") for idx, _ in enumerate(inputs)]
            yield from reversed(pairs)

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.keyword_extraction_batch",
            fake_batch_reversed,
        )
        chunks = [self._text_chunk(i) for i in range(3)]
        AutoKeywordsEnricher(settings=Settings()).enrich(chunks, {}, {})

        assert chunks[0]["important_kwd"] == ["kw_0"]
        assert chunks[1]["important_kwd"] == ["kw_1"]
        assert chunks[2]["important_kwd"] == ["kw_2"]

    def test_auto_keywords_cache_skip(self, monkeypatch) -> None:
        """Chunks already in cache do not trigger keyword_extraction_batch."""
        self._patch_client_init(monkeypatch)
        batch_called: list[bool] = []

        def fake_batch(self, inputs, *, max_concurrency):
            batch_called.append(True)
            return iter([])

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.keyword_extraction_batch",
            fake_batch,
        )
        content = "Cash increased."
        context: dict = {}
        load_cache(context, "auto_keywords")[("gpt-4.1-nano", 0.2, 3, content)] = "cash, revenue"

        chunks = [{"chunk_id": "c1", "chunk_type": "text", "content": content}]
        AutoKeywordsEnricher(settings=Settings()).enrich(chunks, {}, context)

        assert batch_called == []
        assert chunks[0]["important_kwd"] == ["cash", "revenue"]

    def test_auto_keywords_monotonic_progress(self, monkeypatch) -> None:
        """processed_chunks in step_progress events increases monotonically."""
        self._patch_client_init(monkeypatch)

        def fake_batch(self, inputs, *, max_concurrency):
            for idx, _ in enumerate(inputs):
                yield (idx, "cash")

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.keyword_extraction_batch",
            fake_batch,
        )
        chunks = [self._text_chunk(i) for i in range(3)]
        events: list[dict] = []
        AutoKeywordsEnricher(settings=Settings()).enrich(
            chunks, {"progress_every": 1}, {"progress_callback": events.append}
        )

        progress = [e for e in events if e["event"] == "step_progress"]
        assert len(progress) >= 2
        counts = [e["processed_chunks"] for e in progress]
        assert all(a <= b for a, b in zip(counts, counts[1:], strict=False))
        assert counts[-1] == 3

    def test_auto_keywords_fail_fast(self, monkeypatch) -> None:
        """First exception from keyword_extraction_batch propagates; enrichment aborts."""
        self._patch_client_init(monkeypatch)

        def fake_batch_raises(self, inputs, *, max_concurrency):
            yield (0, "cash")
            raise RuntimeError("OpenAI error")

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.keyword_extraction_batch",
            fake_batch_raises,
        )
        chunks = [self._text_chunk(0), self._text_chunk(1)]
        with pytest.raises(RuntimeError, match="OpenAI error"):
            AutoKeywordsEnricher(settings=Settings()).enrich(chunks, {}, {})

    # ─── AutoQuestionsEnricher ────────────────────────────────────────────────

    def test_auto_questions_default_max_concurrency(self, monkeypatch) -> None:
        """Omitting max_concurrency passes 1 to question_proposal_batch."""
        self._patch_client_init(monkeypatch)
        captured: list[int] = []

        def fake_batch(self, inputs, *, max_concurrency):
            captured.append(max_concurrency)
            for idx, _ in enumerate(inputs):
                yield (idx, "What is cash?\nWhat changed?")

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.question_proposal_batch",
            fake_batch,
        )
        chunks = [self._text_chunk(0)]
        AutoQuestionsEnricher(settings=Settings()).enrich(chunks, {}, {})

        assert captured == [1]
        assert chunks[0]["question_kwd"] == ["What is cash?", "What changed?"]

    def test_auto_questions_custom_max_concurrency(self, monkeypatch) -> None:
        """Explicit max_concurrency=6 is forwarded to question_proposal_batch."""
        self._patch_client_init(monkeypatch)
        captured: list[int] = []

        def fake_batch(self, inputs, *, max_concurrency):
            captured.append(max_concurrency)
            for idx, _ in enumerate(inputs):
                yield (idx, "Question?")

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.question_proposal_batch",
            fake_batch,
        )
        AutoQuestionsEnricher(settings=Settings()).enrich(
            [self._text_chunk(0)], {"max_concurrency": 6}, {}
        )

        assert captured == [6]

    def test_auto_questions_out_of_order_completion(self, monkeypatch) -> None:
        """Results yielded in reversed idx order are written to the correct chunks."""
        self._patch_client_init(monkeypatch)

        def fake_batch_reversed(self, inputs, *, max_concurrency):
            pairs = [(idx, f"Question {idx}?") for idx, _ in enumerate(inputs)]
            yield from reversed(pairs)

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.question_proposal_batch",
            fake_batch_reversed,
        )
        chunks = [self._text_chunk(i) for i in range(3)]
        AutoQuestionsEnricher(settings=Settings()).enrich(chunks, {}, {})

        assert chunks[0]["question_kwd"] == ["Question 0?"]
        assert chunks[1]["question_kwd"] == ["Question 1?"]
        assert chunks[2]["question_kwd"] == ["Question 2?"]

    def test_auto_questions_cache_skip(self, monkeypatch) -> None:
        """Chunks already in cache do not trigger question_proposal_batch."""
        self._patch_client_init(monkeypatch)
        batch_called: list[bool] = []

        def fake_batch(self, inputs, *, max_concurrency):
            batch_called.append(True)
            return iter([])

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.question_proposal_batch",
            fake_batch,
        )
        content = "Revenue grew."
        context: dict = {}
        load_cache(context, "auto_questions")[("gpt-4.1-nano", 0.2, 3, content)] = (
            "What drove revenue?\nBy how much?"
        )

        chunks = [{"chunk_id": "c1", "chunk_type": "text", "content": content}]
        AutoQuestionsEnricher(settings=Settings()).enrich(chunks, {}, context)

        assert batch_called == []
        assert chunks[0]["question_kwd"] == ["What drove revenue?", "By how much?"]

    def test_auto_questions_monotonic_progress(self, monkeypatch) -> None:
        """processed_chunks in step_progress events increases monotonically."""
        self._patch_client_init(monkeypatch)

        def fake_batch(self, inputs, *, max_concurrency):
            for idx, _ in enumerate(inputs):
                yield (idx, "Question?")

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.question_proposal_batch",
            fake_batch,
        )
        chunks = [self._text_chunk(i) for i in range(3)]
        events: list[dict] = []
        AutoQuestionsEnricher(settings=Settings()).enrich(
            chunks, {"progress_every": 1}, {"progress_callback": events.append}
        )

        progress = [e for e in events if e["event"] == "step_progress"]
        assert len(progress) >= 2
        counts = [e["processed_chunks"] for e in progress]
        assert all(a <= b for a, b in zip(counts, counts[1:], strict=False))
        assert counts[-1] == 3

    def test_auto_questions_fail_fast(self, monkeypatch) -> None:
        """First exception from question_proposal_batch propagates; enrichment aborts."""
        self._patch_client_init(monkeypatch)

        def fake_batch_raises(self, inputs, *, max_concurrency):
            yield (0, "Question?")
            raise RuntimeError("Rate limit exceeded")

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.question_proposal_batch",
            fake_batch_raises,
        )
        chunks = [self._text_chunk(0), self._text_chunk(1)]
        with pytest.raises(RuntimeError, match="Rate limit exceeded"):
            AutoQuestionsEnricher(settings=Settings()).enrich(chunks, {}, {})

    # ─── TableSummaryEnricher ─────────────────────────────────────────────────

    def test_table_summary_default_max_concurrency(self, monkeypatch) -> None:
        """Omitting max_concurrency passes 1 to table_summary_batch."""
        self._patch_client_init(monkeypatch)
        captured: list[int] = []

        def fake_batch(self, inputs, *, max_concurrency):
            captured.append(max_concurrency)
            for idx, _ in enumerate(inputs):
                yield (idx, "The table shows cash balances.")

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.table_summary_batch",
            fake_batch,
        )
        chunks = [self._table_chunk(0)]
        TableSummaryEnricher(settings=Settings()).enrich(chunks, {}, {})

        assert captured == [1]
        assert chunks[0]["summary_kwd"] == "The table shows cash balances."

    def test_table_summary_custom_max_concurrency(self, monkeypatch) -> None:
        """Explicit max_concurrency=3 is forwarded to table_summary_batch."""
        self._patch_client_init(monkeypatch)
        captured: list[int] = []

        def fake_batch(self, inputs, *, max_concurrency):
            captured.append(max_concurrency)
            for idx, _ in enumerate(inputs):
                yield (idx, "Summary.")

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.table_summary_batch",
            fake_batch,
        )
        TableSummaryEnricher(settings=Settings()).enrich(
            [self._table_chunk(0)], {"max_concurrency": 3}, {}
        )

        assert captured == [3]

    def test_table_summary_out_of_order_completion(self, monkeypatch) -> None:
        """Results yielded in reversed idx order are written to the correct chunks."""
        self._patch_client_init(monkeypatch)

        def fake_batch_reversed(self, inputs, *, max_concurrency):
            pairs = [(idx, f"Summary {idx}.") for idx, _ in enumerate(inputs)]
            yield from reversed(pairs)

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.table_summary_batch",
            fake_batch_reversed,
        )
        chunks = [self._table_chunk(i) for i in range(3)]
        TableSummaryEnricher(settings=Settings()).enrich(chunks, {}, {})

        assert chunks[0]["summary_kwd"] == "Summary 0."
        assert chunks[1]["summary_kwd"] == "Summary 1."
        assert chunks[2]["summary_kwd"] == "Summary 2."

    def test_table_summary_cache_skip(self, monkeypatch) -> None:
        """Table chunks already in cache do not trigger table_summary_batch."""
        self._patch_client_init(monkeypatch)
        batch_called: list[bool] = []

        def fake_batch(self, inputs, *, max_concurrency):
            batch_called.append(True)
            return iter([])

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.table_summary_batch",
            fake_batch,
        )
        chunk = self._table_chunk(1)
        context: dict = {}
        # heading = "SECTION", table_body from table_text = "Row 1 | 100 | 200"
        cache_key = (
            "gpt-4.1-nano",
            0.0,
            "50-100",
            "<default>",
            "SECTION",
            "Row 1 | 100 | 200",
            "",
            "",
        )
        load_cache(context, "table_summary")[cache_key] = "Pre-cached summary."

        TableSummaryEnricher(settings=Settings()).enrich([chunk], {}, context)

        assert batch_called == []
        assert chunk["summary_kwd"] == "Pre-cached summary."

    def test_table_summary_monotonic_progress(self, monkeypatch) -> None:
        """processed_chunks in step_progress events increases monotonically."""
        self._patch_client_init(monkeypatch)

        def fake_batch(self, inputs, *, max_concurrency):
            for idx, _ in enumerate(inputs):
                yield (idx, "Summary.")

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.table_summary_batch",
            fake_batch,
        )
        chunks = [self._table_chunk(i) for i in range(3)]
        events: list[dict] = []
        TableSummaryEnricher(settings=Settings()).enrich(
            chunks, {"progress_every": 1}, {"progress_callback": events.append}
        )

        progress = [e for e in events if e["event"] == "step_progress"]
        assert len(progress) >= 2
        counts = [e["processed_chunks"] for e in progress]
        assert all(a <= b for a, b in zip(counts, counts[1:], strict=False))
        assert counts[-1] == 3

    def test_table_summary_fail_fast(self, monkeypatch) -> None:
        """First exception from table_summary_batch propagates; enrichment aborts."""
        self._patch_client_init(monkeypatch)

        def fake_batch_raises(self, inputs, *, max_concurrency):
            yield (0, "Summary.")
            raise RuntimeError("Context length exceeded")

        monkeypatch.setattr(
            "xrag.core.enrichment.llm.OpenAIEnrichmentClient.table_summary_batch",
            fake_batch_raises,
        )
        chunks = [self._table_chunk(0), self._table_chunk(1)]
        with pytest.raises(RuntimeError, match="Context length exceeded"):
            TableSummaryEnricher(settings=Settings()).enrich(chunks, {}, {})

    # ─── TableContextEnricher ─────────────────────────────────────────────────

    def test_table_context_ignores_max_concurrency(self) -> None:
        """max_concurrency in options does not affect table_context output."""
        chunks = [
            {
                "chunk_id": "c1",
                "chunk_type": "text",
                "content": "Preceding context text.",
                "heading_path": ["SECTION"],
            },
            {
                "chunk_id": "t1",
                "chunk_type": "table",
                "content": "Cash | 100",
                "table_text": "Cash | 100",
                "heading_path": ["SECTION"],
            },
        ]
        result = TableContextEnricher(settings=Settings()).enrich(
            chunks, {"table_context_size": 50, "max_concurrency": 8}, {}
        )
        assert result[1].get("pre_text") is not None
