from __future__ import annotations

from typing import Any

from src.config.models import EnrichmentConfig
from src.core.enrichment.factory import build_enricher


def run_enrichment_pipeline(
    chunks: list[dict[str, Any]],
    config: EnrichmentConfig,
) -> list[dict[str, Any]]:
    """Run an ordered enrichment pipeline over a chunk list."""
    enriched = [dict(chunk) for chunk in chunks]
    context: dict[str, Any] = {}

    for step_name in config.pipeline:
        enricher = build_enricher(step_name)
        step_options = config.options.get(step_name, {})
        enriched = enricher.enrich(enriched, step_options, context)

    return enriched
