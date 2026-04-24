"""LLM-powered eval dataset generator producing diverse QA categories.

Generates questions across five categories:
- direct_lookup: factual Q&A grounded in a single chunk
- semantic_paraphrase: rewrites of direct_lookup questions
- table_lookup: LLM-generated from table chunks
- multi_hop: questions requiring synthesis across chunk pairs
- no_answer: plausible but unanswerable questions
"""
from __future__ import annotations

import logging
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from src.config.models import LlmConfig
from src.config.settings import get_settings
from src.core.dataset_generation.base import BaseDatasetGenerator
from src.core.dataset_generation.template import _validate_examples

logger = logging.getLogger(__name__)


def _log(msg: str) -> None:
    """Print progress to stderr."""
    print(msg, file=sys.stderr, flush=True)

_DEFAULT_DISTRIBUTION = {
    "direct_lookup": 15,
    "semantic_paraphrase": 8,
    "table_lookup": 8,
    "multi_hop": 6,
    "no_answer": 3,
}

_FACT_PATTERN = re.compile(r"\$[\d,]+|\d{4}|\d+\.\d+%|\d+%")
_ENTITY_PATTERN = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")

# ---------------------------------------------------------------------------
# Pydantic response models for structured LLM output
# ---------------------------------------------------------------------------


class GeneratedQA(BaseModel):
    """A single LLM-generated question-answer pair."""

    question: str
    answer: str
    answer_type: Literal["numeric", "string"]
    difficulty: Literal["easy", "medium", "hard"]
    evidence_chunk_id: str


class DirectLookupResponse(BaseModel):
    """Batch response for direct_lookup generation."""

    questions: list[GeneratedQA]


class ParaphrasedQuestion(BaseModel):
    """A semantically paraphrased question."""

    original_question: str
    paraphrased_question: str


class ParaphraseResponse(BaseModel):
    """Batch response for semantic_paraphrase generation."""

    paraphrases: list[ParaphrasedQuestion]


class MultiHopQA(BaseModel):
    """A multi-hop question requiring two chunks."""

    question: str
    answer: str
    answer_type: Literal["numeric", "string"]
    difficulty: Literal["medium", "hard"]
    evidence_chunk_ids: list[str]


class MultiHopResponse(BaseModel):
    """Batch response for multi_hop generation."""

    questions: list[MultiHopQA]


class NoAnswerQuestion(BaseModel):
    """A plausible but unanswerable question."""

    question: str
    why_unanswerable: str


class NoAnswerResponse(BaseModel):
    """Batch response for no_answer generation."""

    questions: list[NoAnswerQuestion]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _format_chunk(chunk: dict[str, Any]) -> str:
    """Format a chunk for inclusion in an LLM prompt."""
    heading = " > ".join(chunk.get("heading_path", []))
    return (
        f"--- Chunk ID: {chunk['chunk_id']} | "
        f"Type: {chunk.get('chunk_type', '?')} | "
        f"Heading: {heading} ---\n"
        f"{chunk.get('content', '')}"
    )


def _build_example(
    *,
    question: str,
    answer: str,
    answer_type: str,
    reasoning_type: str,
    difficulty: str,
    doc_id: str,
    chunk_strategy: str,
    evidence_chunk_ids: list[str],
    evidence_element_ids: list[str],
    page_numbers: list[int],
    category: str,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a QA example dict matching the testset.jsonl schema."""
    metadata: dict[str, Any] = {
        "generator_provider": "llm",
        "category": category,
        "validation_status": "valid",
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    return {
        "example_id": "",  # assigned in run()
        "question": question,
        "answer": answer,
        "answer_type": answer_type,
        "reasoning_type": reasoning_type,
        "difficulty": difficulty,
        "doc_id": doc_id,
        "chunk_strategy": chunk_strategy,
        "evidence_chunk_ids": evidence_chunk_ids,
        "evidence_element_ids": evidence_element_ids,
        "page_numbers": page_numbers,
        "metadata": metadata,
    }


def _chunk_metadata(chunk: dict[str, Any]) -> tuple[str, str, list[str], list[int]]:
    """Extract (doc_id, chunk_strategy, element_ids, page_numbers) from a chunk."""
    doc_id = chunk.get("doc_id", "document")
    strategy = chunk.get("chunk_strategy", "section_table")
    elem_ids = chunk.get("source_element_ids", [])
    page = chunk.get("page_number")
    pages = [page] if page else []
    return doc_id, strategy, elem_ids, pages


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------


class LlmDatasetGenerator(BaseDatasetGenerator):
    """LLM-powered dataset generator producing diverse QA categories."""

    def __init__(self, llm_config: LlmConfig) -> None:
        settings = get_settings()
        self._llm = ChatOpenAI(
            model=llm_config.model,
            temperature=llm_config.temperature,
            api_key=settings.openai_api_key,
        )
        self._llm_config = llm_config

    def run(
        self, chunks: list[dict[str, Any]], options: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Generate QA items across all categories.

        Args:
            chunks: Flattened list of chunk dicts.
            options: Provider options. Supports ``distribution`` dict.

        Returns:
            Validated list of QA example dicts.
        """
        dist = options.get("distribution", _DEFAULT_DISTRIBUTION)
        chunk_ids = {c["chunk_id"] for c in chunks if "chunk_id" in c}
        chunk_map = {c["chunk_id"]: c for c in chunks if "chunk_id" in c}

        all_examples: list[dict[str, Any]] = []

        # Phase A: run the 4 independent categories in parallel
        # (table_lookup, direct_lookup, multi_hop, no_answer)
        table_count = dist.get("table_lookup", 0)
        direct_count = dist.get("direct_lookup", 0)
        mh_count = dist.get("multi_hop", 0)
        na_count = dist.get("no_answer", 0)

        def _timed(name: str, fn: Any, *args: Any) -> list[dict[str, Any]]:
            t = time.time()
            result = fn(*args)
            _log(f"  {name:22s}{len(result):2d}/{args[-1]} ({time.time()-t:.1f}s)")
            return result

        direct_examples: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {}
            if table_count > 0:
                futures["table_lookup"] = pool.submit(
                    _timed, "table_lookup:", self._generate_table_lookup,
                    chunks, table_count,
                )
            if direct_count > 0:
                futures["direct_lookup"] = pool.submit(
                    _timed, "direct_lookup:", self._generate_direct_lookup,
                    chunks, direct_count,
                )
            if mh_count > 0:
                futures["multi_hop"] = pool.submit(
                    _timed, "multi_hop:", self._generate_multi_hop,
                    chunks, mh_count,
                )
            if na_count > 0:
                futures["no_answer"] = pool.submit(
                    _timed, "no_answer:", self._generate_no_answer,
                    chunks, na_count,
                )

            # Preserve output ordering (table_lookup first, etc.)
            for key in ("table_lookup", "direct_lookup", "multi_hop", "no_answer"):
                if key in futures:
                    items = futures[key].result()
                    if key == "direct_lookup":
                        direct_examples = items
                    all_examples.extend(items)

        # Phase B: semantic_paraphrase depends on direct_lookup, so run after
        para_count = dist.get("semantic_paraphrase", 0)
        if para_count > 0 and direct_examples:
            t = time.time()
            para_examples = self._generate_semantic_paraphrase(
                direct_examples, para_count
            )
            n = len(para_examples)
            _log(f"  semantic_paraphrase:  {n:2d}/{para_count} ({time.time()-t:.1f}s)")
            all_examples.extend(para_examples)

        # Assign sequential example_ids
        doc_id = chunks[0].get("doc_id", "document") if chunks else "document"
        for i, ex in enumerate(all_examples, 1):
            ex["example_id"] = f"{doc_id}:qa:{i:04d}"

        # Validate: LLM-specific then shared
        pre_count = len(all_examples)
        validated = self._validate_llm_examples(all_examples, chunk_ids, chunk_map)
        validated = _validate_examples(validated, chunk_ids)
        rejected = pre_count - len(validated)
        if rejected:
            _log(f"  validation: {rejected} rejected")

        return validated

    # ------------------------------------------------------------------
    # Category: table_lookup
    # ------------------------------------------------------------------

    def _generate_table_lookup(
        self, chunks: list[dict[str, Any]], count: int
    ) -> list[dict[str, Any]]:
        """Generate table lookup questions from table chunks using LLM."""
        table_chunks = [
            c for c in chunks
            if c.get("chunk_type") == "table" and c.get("table_html")
        ]
        if not table_chunks:
            logger.warning("No table chunks for table_lookup")
            return []

        # Pick enough table chunks to generate the requested count
        selected_chunks = table_chunks[: max(count, len(table_chunks))]
        chunks_text = "\n\n".join(_format_chunk(c) for c in selected_chunks)
        chunk_ids_list = ", ".join(c["chunk_id"] for c in selected_chunks)

        prompt = (
            "You are a QA dataset generator for evaluating a financial "
            "document retrieval system.\n\n"
            f"Generate exactly {count} questions that ask for a specific "
            "value from the financial tables below. Each question should "
            "target a single cell value (a number, dollar amount, or "
            "percentage) from one table.\n\n"
            "Rules:\n"
            "- Each question must be answerable from exactly ONE table "
            "chunk\n"
            "- The answer must be a specific value directly readable from "
            "the table\n"
            "- Include the dollar sign and original formatting in the "
            "answer\n"
            "- Set answer_type to 'numeric'\n"
            "- Set evidence_chunk_id to the exact chunk_id containing "
            f"the answer (must be one of: {chunk_ids_list})\n"
            "- Vary the tables and rows you pick from — do not repeat "
            "the same row or table\n"
            "- Prefer questions that ask about a specific period "
            "(e.g., 'as of December 31, 2024')\n\n"
            f"Tables:\n{chunks_text}"
        )

        try:
            structured_llm = self._llm.with_structured_output(
                DirectLookupResponse
            )
            response: DirectLookupResponse = structured_llm.invoke(prompt)
        except Exception:
            logger.exception("table_lookup LLM call failed")
            return []

        chunk_map = {c["chunk_id"]: c for c in selected_chunks}
        examples: list[dict[str, Any]] = []
        for qa in response.questions:
            chunk = chunk_map.get(qa.evidence_chunk_id)
            if not chunk:
                continue
            doc_id, strategy, elem_ids, pages = _chunk_metadata(chunk)
            examples.append(
                _build_example(
                    question=qa.question,
                    answer=qa.answer,
                    answer_type="numeric",
                    reasoning_type="table_lookup",
                    difficulty=qa.difficulty,
                    doc_id=doc_id,
                    chunk_strategy=strategy,
                    evidence_chunk_ids=[qa.evidence_chunk_id],
                    evidence_element_ids=elem_ids,
                    page_numbers=pages,
                    category="table_lookup",
                )
            )
        return examples[:count]

    # ------------------------------------------------------------------
    # Category: direct_lookup
    # ------------------------------------------------------------------

    def _generate_direct_lookup(
        self, chunks: list[dict[str, Any]], count: int
    ) -> list[dict[str, Any]]:
        """Generate direct lookup questions from content-rich chunks."""
        candidates = self._select_factual_chunks(chunks, count * 3)
        if not candidates:
            logger.warning("No suitable chunks for direct_lookup")
            return []

        examples: list[dict[str, Any]] = []
        batch_size = 6
        for i in range(0, len(candidates), batch_size):
            if len(examples) >= count:
                break
            batch = candidates[i : i + batch_size]
            needed = count - len(examples)
            batch_results = self._call_direct_lookup(batch, needed)
            examples.extend(batch_results)

        return examples[:count]

    def _select_factual_chunks(
        self, chunks: list[dict[str, Any]], max_count: int
    ) -> list[dict[str, Any]]:
        """Select chunks likely to contain extractable facts."""
        scored: list[tuple[float, dict[str, Any]]] = []
        for c in chunks:
            content = c.get("content", "")
            if len(content) < 100:
                continue
            score = 0.0
            score += len(_FACT_PATTERN.findall(content)) * 2.0
            score += len(_ENTITY_PATTERN.findall(content)) * 0.5
            if c.get("chunk_type") == "section":
                score += 1.0
            scored.append((score, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        # Mix in some randomness to get variety
        top = [c for _, c in scored[: max_count * 2]]
        random.shuffle(top)
        return top[:max_count]

    def _call_direct_lookup(
        self, chunks: list[dict[str, Any]], count: int
    ) -> list[dict[str, Any]]:
        """Call LLM to generate direct lookup questions from a batch of chunks."""
        chunks_text = "\n\n".join(_format_chunk(c) for c in chunks)
        chunk_ids_list = ", ".join(c["chunk_id"] for c in chunks)

        prompt = (
            "You are a QA dataset generator for evaluating a financial document "
            "retrieval system.\n\n"
            f"Generate exactly {count} factual questions from the chunks below. "
            "Each question must be answerable from exactly ONE chunk.\n\n"
            "Rules:\n"
            "- Target specific facts: numbers, dollar amounts, dates, percentages, "
            "entity names\n"
            "- The answer must be directly extractable from the chunk text\n"
            "- Set answer_type to 'numeric' for numbers/dollar amounts, 'string' "
            "otherwise\n"
            "- Set evidence_chunk_id to the exact chunk_id containing the answer "
            f"(must be one of: {chunk_ids_list})\n"
            "- Vary difficulty: most easy, some medium\n"
            "- Do NOT ask about table structure or formatting\n\n"
            f"Chunks:\n{chunks_text}"
        )

        try:
            structured_llm = self._llm.with_structured_output(DirectLookupResponse)
            response: DirectLookupResponse = structured_llm.invoke(prompt)
        except Exception:
            logger.exception("direct_lookup LLM call failed")
            return []

        chunk_map = {c["chunk_id"]: c for c in chunks}
        examples: list[dict[str, Any]] = []
        for qa in response.questions:
            chunk = chunk_map.get(qa.evidence_chunk_id)
            if not chunk:
                continue
            doc_id, strategy, elem_ids, pages = _chunk_metadata(chunk)
            examples.append(
                _build_example(
                    question=qa.question,
                    answer=qa.answer,
                    answer_type=qa.answer_type,
                    reasoning_type="direct_lookup",
                    difficulty=qa.difficulty,
                    doc_id=doc_id,
                    chunk_strategy=strategy,
                    evidence_chunk_ids=[qa.evidence_chunk_id],
                    evidence_element_ids=elem_ids,
                    page_numbers=pages,
                    category="direct_lookup",
                )
            )
        return examples

    # ------------------------------------------------------------------
    # Category: semantic_paraphrase
    # ------------------------------------------------------------------

    def _generate_semantic_paraphrase(
        self, direct_examples: list[dict[str, Any]], count: int
    ) -> list[dict[str, Any]]:
        """Rephrase direct_lookup questions with different vocabulary."""
        sources = direct_examples[:count]
        if not sources:
            return []

        questions_text = "\n".join(
            f"{i+1}. {ex['question']}" for i, ex in enumerate(sources)
        )

        prompt = (
            "Rephrase each question below using completely different words and "
            "sentence structure, while preserving the exact same meaning. The "
            "answer must remain identical.\n\n"
            "Do NOT change the factual content. Only change vocabulary and "
            "phrasing.\n\n"
            f"Questions:\n{questions_text}"
        )

        try:
            structured_llm = self._llm.with_structured_output(ParaphraseResponse)
            response: ParaphraseResponse = structured_llm.invoke(prompt)
        except Exception:
            logger.exception("semantic_paraphrase LLM call failed")
            return []

        # Map original questions to source examples
        orig_map = {ex["question"]: ex for ex in sources}
        examples: list[dict[str, Any]] = []
        for para in response.paraphrases:
            source = orig_map.get(para.original_question)
            if not source:
                # Try fuzzy match: find the closest original
                for orig_q, orig_ex in orig_map.items():
                    prefix_match = (
                        orig_q[:30] in para.original_question
                        or para.original_question[:30] in orig_q
                    )
                    if prefix_match:
                        source = orig_ex
                        break
            if not source:
                continue

            ex = _build_example(
                question=para.paraphrased_question,
                answer=source["answer"],
                answer_type=source["answer_type"],
                reasoning_type="semantic_paraphrase",
                difficulty="medium",
                doc_id=source["doc_id"],
                chunk_strategy=source["chunk_strategy"],
                evidence_chunk_ids=source["evidence_chunk_ids"],
                evidence_element_ids=source.get("evidence_element_ids", []),
                page_numbers=source.get("page_numbers", []),
                category="semantic_paraphrase",
                extra_metadata={"original_question": source["question"]},
            )
            examples.append(ex)

        return examples[:count]

    # ------------------------------------------------------------------
    # Category: multi_hop
    # ------------------------------------------------------------------

    def _generate_multi_hop(
        self, chunks: list[dict[str, Any]], count: int
    ) -> list[dict[str, Any]]:
        """Generate questions requiring synthesis from chunk pairs."""
        pairs = self._select_chunk_pairs(chunks, count * 2)
        if not pairs:
            logger.warning("No suitable chunk pairs for multi_hop")
            return []

        examples: list[dict[str, Any]] = []
        for chunk_a, chunk_b in pairs:
            if len(examples) >= count:
                break
            result = self._call_multi_hop(chunk_a, chunk_b)
            if result:
                examples.append(result)

        return examples[:count]

    def _select_chunk_pairs(
        self,
        chunks: list[dict[str, Any]],
        max_pairs: int,
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Select chunk pairs suitable for multi-hop questions."""
        content_chunks = [
            c for c in chunks if len(c.get("content", "")) > 100
        ]

        # Group by top-level heading
        groups: dict[str, list[dict[str, Any]]] = {}
        for c in content_chunks:
            hp = c.get("heading_path", [])
            key = hp[0] if hp else "__no_heading__"
            groups.setdefault(key, []).append(c)

        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []

        # Intra-section pairs
        for group in groups.values():
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, min(i + 3, len(group))):
                    pairs.append((group[i], group[j]))

        random.shuffle(pairs)
        return pairs[:max_pairs]

    def _call_multi_hop(
        self, chunk_a: dict[str, Any], chunk_b: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Call LLM to generate one multi-hop question from a chunk pair."""
        chunks_text = (
            f"{_format_chunk(chunk_a)}\n\n{_format_chunk(chunk_b)}"
        )
        valid_ids = f"{chunk_a['chunk_id']}, {chunk_b['chunk_id']}"

        prompt = (
            "You are generating a multi-hop question for a RAG evaluation dataset.\n\n"
            "Given the two document chunks below, generate ONE question that "
            "requires information from BOTH chunks to answer fully. The question "
            "should NOT be answerable from either chunk alone.\n\n"
            "Rules:\n"
            "- The answer must combine facts from both chunks\n"
            f"- Set evidence_chunk_ids to exactly [{valid_ids}]\n"
            "- Prefer questions involving comparison, calculation, or synthesis\n"
            "- Set answer_type to 'numeric' for numbers/dollar amounts, "
            "'string' otherwise\n\n"
            f"Chunks:\n{chunks_text}"
        )

        try:
            structured_llm = self._llm.with_structured_output(MultiHopResponse)
            response: MultiHopResponse = structured_llm.invoke(prompt)
        except Exception:
            logger.exception("multi_hop LLM call failed for pair")
            return None

        if not response.questions:
            return None

        qa = response.questions[0]
        doc_id_a, strategy_a, elem_ids_a, pages_a = _chunk_metadata(chunk_a)
        _, _, elem_ids_b, pages_b = _chunk_metadata(chunk_b)

        return _build_example(
            question=qa.question,
            answer=qa.answer,
            answer_type=qa.answer_type,
            reasoning_type="multi_hop",
            difficulty=qa.difficulty,
            doc_id=doc_id_a,
            chunk_strategy=strategy_a,
            evidence_chunk_ids=[chunk_a["chunk_id"], chunk_b["chunk_id"]],
            evidence_element_ids=elem_ids_a + elem_ids_b,
            page_numbers=sorted(set(pages_a + pages_b)),
            category="multi_hop",
        )

    # ------------------------------------------------------------------
    # Category: no_answer
    # ------------------------------------------------------------------

    def _generate_no_answer(
        self, chunks: list[dict[str, Any]], count: int
    ) -> list[dict[str, Any]]:
        """Generate plausible but unanswerable questions."""
        # Sample diverse chunks for context
        content_chunks = [c for c in chunks if len(c.get("content", "")) > 80]
        sample = random.sample(content_chunks, min(12, len(content_chunks)))
        chunks_text = "\n\n".join(_format_chunk(c) for c in sample)
        doc_id = chunks[0].get("doc_id", "document") if chunks else "document"

        prompt = (
            "You are generating 'no answer' test questions for a RAG evaluation "
            "dataset.\n\n"
            "Given these document chunks from a financial filing, generate exactly "
            f"{count} questions that:\n"
            "1. Sound plausible and related to the document's domain\n"
            "2. CANNOT be answered from any of the provided chunks\n"
            "3. Ask about information that is NOT present (e.g., future projections "
            "not in the doc, competitor details, metrics not reported)\n\n"
            "Do NOT generate trivial or obviously irrelevant questions.\n\n"
            f"Chunks:\n{chunks_text}"
        )

        try:
            structured_llm = self._llm.with_structured_output(NoAnswerResponse)
            response: NoAnswerResponse = structured_llm.invoke(prompt)
        except Exception:
            logger.exception("no_answer LLM call failed")
            return []

        examples: list[dict[str, Any]] = []
        for qa in response.questions:
            examples.append(
                _build_example(
                    question=qa.question,
                    answer="This information is not available in the document.",
                    answer_type="string",
                    reasoning_type="no_answer",
                    difficulty="hard",
                    doc_id=doc_id,
                    chunk_strategy="section_table",
                    evidence_chunk_ids=[],
                    evidence_element_ids=[],
                    page_numbers=[],
                    category="no_answer",
                    extra_metadata={"why_unanswerable": qa.why_unanswerable},
                )
            )

        return examples[:count]

    # ------------------------------------------------------------------
    # LLM-specific validation
    # ------------------------------------------------------------------

    def _validate_llm_examples(
        self,
        examples: list[dict[str, Any]],
        valid_chunk_ids: set[str],
        chunk_map: dict[str, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Validate LLM-generated examples before shared validation."""
        validated: list[dict[str, Any]] = []
        for ex in examples:
            category = ex.get("metadata", {}).get("category", "")

            # Check evidence chunk IDs exist (except no_answer)
            if category != "no_answer":
                bad_ids = [
                    cid for cid in ex.get("evidence_chunk_ids", [])
                    if cid not in valid_chunk_ids
                ]
                if bad_ids:
                    logger.warning(
                        "Rejected %s: hallucinated chunk_ids %s",
                        ex.get("question", "")[:50],
                        bad_ids,
                    )
                    continue

            # For direct_lookup: check answer groundedness
            if category == "direct_lookup":
                chunk_ids = ex.get("evidence_chunk_ids", [])
                if chunk_ids:
                    chunk = chunk_map.get(chunk_ids[0])
                    if chunk:
                        content = chunk.get("content", "").lower()
                        answer_norm = ex.get("answer", "").lower().strip()
                        if answer_norm and answer_norm not in content:
                            ex["metadata"]["validation_status"] = "needs_review"

            # For no_answer: ensure empty evidence
            if category == "no_answer" and ex.get("evidence_chunk_ids"):
                ex["evidence_chunk_ids"] = []

            validated.append(ex)

        return validated
