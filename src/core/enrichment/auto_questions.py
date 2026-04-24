from __future__ import annotations

from typing import Any

from src.core.enrichment.base import BaseEnricher
from src.core.enrichment.common import (
    get_chunk_text,
    load_cache,
    preserve_existing_list,
    tokenize_text,
)
from src.core.enrichment.llm import OpenAIEnrichmentClient


class AutoQuestionsEnricher(BaseEnricher):
    """RAGFlow-style LLM question generation for each chunk."""

    def enrich(
        self,
        chunks: list[dict[str, Any]],
        options: dict[str, Any],
        context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Populate ``question_kwd`` and ``question_tks`` fields."""
        topn = int(options.get("topn", 3))
        if topn <= 0:
            return chunks

        model = str(options.get("model", "gpt-4.1-mini"))
        temperature = float(options.get("temperature", 0.2))
        client = OpenAIEnrichmentClient(model=model, temperature=temperature)
        cache = load_cache(context, "auto_questions")

        for chunk in chunks:
            content = get_chunk_text(chunk).strip()
            if not content:
                continue
            cache_key = (model, temperature, topn, content)
            result = cache.get(cache_key)
            if result is None:
                result = client.question_proposal(content, topn)
                cache[cache_key] = result

            questions = [item.strip() for item in result.splitlines() if item.strip()]
            preserve_existing_list(chunk, "question_kwd", questions)
            if questions:
                chunk["question_tks"] = tokenize_text("\n".join(questions))
            else:
                chunk.pop("question_tks", None)

        return chunks
