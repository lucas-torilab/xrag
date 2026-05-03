from __future__ import annotations

from xrag.config.settings import Settings
from xrag.core.enrichment.auto_keywords import AutoKeywordsEnricher
from xrag.core.enrichment.auto_questions import AutoQuestionsEnricher
from xrag.core.enrichment.base import BaseEnricher
from xrag.core.enrichment.table_context import TableContextEnricher
from xrag.core.enrichment.table_summary import TableSummaryEnricher


def build_enricher(name: str, *, settings: Settings) -> BaseEnricher:
    """Build one enrichment step by name.

    Args:
        name: Enrichment step identifier.
        settings: Resolved settings supplied by the caller. Mandatory —
            this factory sits below the orchestration boundary defined
            by issue #19, so it never reaches for a process-wide global.
    """
    if name == "table_context":
        return TableContextEnricher(settings=settings)
    if name == "table_summary":
        return TableSummaryEnricher(settings=settings)
    if name == "auto_keywords":
        return AutoKeywordsEnricher(settings=settings)
    if name == "auto_questions":
        return AutoQuestionsEnricher(settings=settings)
    raise ValueError(f"unsupported enrichment step: {name}")
