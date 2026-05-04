from __future__ import annotations

import time
from typing import Any

from xrag.core.enrichment.base import BaseEnricher
from xrag.core.enrichment.common import (
    emit_progress,
    get_chunk_text,
    load_cache,
    preserve_existing_list,
    tokenize_text,
)
from xrag.core.enrichment.llm import OpenAIEnrichmentClient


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

        model = str(options.get("model", "gpt-4.1-nano"))
        temperature = float(options.get("temperature", 0.2))
        max_concurrency = max(1, int(options.get("max_concurrency", 1)))
        progress_every = max(1, int(options.get("progress_every", 10)))
        client = OpenAIEnrichmentClient(
            settings=self._settings, model=model, temperature=temperature
        )
        cache = load_cache(context, "auto_questions")
        started_at = time.perf_counter()

        work_items: list[tuple[dict[str, Any], str]] = [
            (chunk, content) for chunk in chunks if (content := get_chunk_text(chunk).strip())
        ]
        total_chunks = len(work_items)
        if total_chunks == 0:
            return chunks

        cache_hits = 0
        api_calls = 0
        processed = 0

        def _emit(processed_count: int) -> None:
            emit_progress(
                context,
                {
                    "event": "step_progress",
                    "step_name": "auto_questions",
                    "processed_chunks": processed_count,
                    "total_chunks": total_chunks,
                    "cache_hits": cache_hits,
                    "api_calls": api_calls,
                    "elapsed_seconds": round(time.perf_counter() - started_at, 3),
                },
            )

        _emit(0)

        # Partition: apply cache hits immediately; collect indices for LLM batch.
        uncached_indices: list[int] = []
        for work_idx, (chunk, content) in enumerate(work_items):
            cache_key = (model, temperature, topn, content)
            hit = cache.get(cache_key)
            if hit is not None:
                cache_hits += 1
                processed += 1
                _apply_questions(chunk, hit)
                if processed == 1 or processed % progress_every == 0 or processed == total_chunks:
                    _emit(processed)
            else:
                uncached_indices.append(work_idx)

        # Batch LLM calls for uncached items; emit progress per completion.
        if uncached_indices:
            batch_inputs = [(work_items[i][1], topn) for i in uncached_indices]
            for batch_idx, result in client.question_proposal_batch(
                batch_inputs, max_concurrency=max_concurrency
            ):
                work_idx = uncached_indices[batch_idx]
                chunk, content = work_items[work_idx]
                cache[model, temperature, topn, content] = result
                api_calls += 1
                processed += 1
                _apply_questions(chunk, result)
                if processed == 1 or processed % progress_every == 0 or processed == total_chunks:
                    _emit(processed)

        return chunks


def _apply_questions(chunk: dict[str, Any], result: str) -> None:
    questions = [item.strip() for item in result.splitlines() if item.strip()]
    preserve_existing_list(chunk, "question_kwd", questions)
    if questions:
        chunk["question_tks"] = tokenize_text("\n".join(questions))
    else:
        chunk.pop("question_tks", None)
