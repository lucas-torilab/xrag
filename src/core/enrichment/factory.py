from __future__ import annotations

from src.core.enrichment.auto_keywords import AutoKeywordsEnricher
from src.core.enrichment.auto_questions import AutoQuestionsEnricher
from src.core.enrichment.base import BaseEnricher
from src.core.enrichment.table_context import TableContextEnricher
from src.core.enrichment.table_summary import TableSummaryEnricher


def build_enricher(name: str) -> BaseEnricher:
    """Build one enrichment step by name."""
    if name == "table_context":
        return TableContextEnricher()
    if name == "table_summary":
        return TableSummaryEnricher()
    if name == "auto_keywords":
        return AutoKeywordsEnricher()
    if name == "auto_questions":
        return AutoQuestionsEnricher()
    raise ValueError(f"unsupported enrichment step: {name}")
