from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from tools.eval_dataset.base import EvalQuestion
from tools.eval_dataset.factory import build_eval_dataset
from tools.eval_dataset.financebench import FinanceBenchDataset
from tools.eval_dataset.testset import TestsetDataset
from tools.pipelines.eval_run import (
    _aggregate_context_metrics,
    _aggregate_deterministic_metrics,
    _compute_deterministic_metrics,
    _extract_number,
    _numeric_match,
    run_eval_pipeline,
)
from xrag.config.models import (
    AppConfig,
    PipelineConfig,
    ProviderConfig,
    RetrievalConfig,
    SourceConfig,
)
from xrag.pipelines.helpers import count_context_chars, family_key


def _build_financebench_jsonl(tmp_path: Path) -> Path:
    """Create a minimal FinanceBench JSONL fixture."""
    fb_dir = tmp_path / "financebench"
    fb_dir.mkdir()
    data_path = fb_dir / "financebench_merged.jsonl"

    rows = [
        {
            "financebench_id": "fb_001",
            "company": "AMD",
            "doc_name": "AMD_2022_10K",
            "question": "What was AMD revenue in FY2022?",
            "answer": "$23.6 billion",
        },
        {
            "financebench_id": "fb_002",
            "company": "AMD",
            "doc_name": "AMD_2022_10K",
            "question": "What was AMD net income?",
            "answer": "$1.3 billion",
        },
        {
            "financebench_id": "fb_003",
            "company": "Boeing",
            "doc_name": "BOEING_2022_10K",
            "question": "What was Boeing revenue?",
            "answer": "$66.6 billion",
        },
    ]
    with data_path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    return tmp_path


# --- Factory tests ---


def test_build_eval_dataset_financebench() -> None:
    """Factory returns FinanceBenchDataset for 'financebench'."""
    dataset = build_eval_dataset(ProviderConfig(provider="financebench", options={}))
    assert isinstance(dataset, FinanceBenchDataset)


def test_build_eval_dataset_testset() -> None:
    """Factory returns TestsetDataset for 'testset'."""
    dataset = build_eval_dataset(ProviderConfig(provider="testset", options={}))
    assert isinstance(dataset, TestsetDataset)


def test_build_eval_dataset_raises_on_unknown() -> None:
    """Reject unknown eval dataset provider names."""
    with pytest.raises(ValueError, match="unsupported eval dataset provider"):
        build_eval_dataset(ProviderConfig(provider="unknown", options={}))


# --- FinanceBench provider tests ---


def test_financebench_loads_all_questions(tmp_path: Path) -> None:
    """Load all FinanceBench questions without filter."""
    dataset_root = _build_financebench_jsonl(tmp_path)
    dataset = FinanceBenchDataset()
    questions = dataset.load({"root": str(dataset_root)})
    assert len(questions) == 3
    assert questions[0].question_id == "fb_001"
    assert questions[0].ground_truth == "$23.6 billion"


def test_financebench_filter_by_doc(tmp_path: Path) -> None:
    """Filter FinanceBench questions by doc_name."""
    dataset_root = _build_financebench_jsonl(tmp_path)
    dataset = FinanceBenchDataset()
    questions = dataset.load({"root": str(dataset_root), "filter_doc": "AMD_2022_10K"})
    assert len(questions) == 2
    assert all(q.doc_id == "AMD_2022_10K" for q in questions)


def test_financebench_missing_file_raises(tmp_path: Path) -> None:
    """Raise FileNotFoundError when data file is missing."""
    dataset = FinanceBenchDataset()
    with pytest.raises(FileNotFoundError, match="FinanceBench data not found"):
        dataset.load({"root": str(tmp_path)})


# --- Testset provider tests ---


def _build_testset_jsonl(tmp_path: Path) -> Path:
    """Create a minimal testset JSONL fixture."""
    rows = [
        {
            "example_id": "doc1:qa:0001",
            "doc_id": "doc1",
            "question": "What was Cash as of 2024?",
            "answer": "$7,351,900",
            "answer_type": "numeric",
            "reasoning_type": "single_hop_table",
            "difficulty": "easy",
            "evidence_chunk_ids": ["doc1:chunk:12"],
            "page_numbers": [8],
            "metadata": {"generator_provider": "template"},
        },
        {
            "example_id": "doc2:qa:0001",
            "doc_id": "doc2",
            "question": "What was Revenue?",
            "answer": "$100",
            "answer_type": "numeric",
            "reasoning_type": "single_hop_table",
            "difficulty": "easy",
            "evidence_chunk_ids": ["doc2:chunk:5"],
            "page_numbers": [3],
            "metadata": {"generator_provider": "template"},
        },
    ]
    path = tmp_path / "testset.jsonl"
    with path.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return path


def test_testset_loads_questions(tmp_path: Path) -> None:
    """Load generated testset questions with evidence preserved."""
    path = _build_testset_jsonl(tmp_path)
    dataset = TestsetDataset()
    questions = dataset.load({"input": str(path)})
    assert len(questions) == 2
    q = questions[0]
    assert q.question_id == "doc1:qa:0001"
    assert q.doc_id == "doc1"
    assert q.evidence_chunk_ids == ["doc1:chunk:12"]
    assert q.answer_type == "numeric"


def test_testset_filter_by_doc(tmp_path: Path) -> None:
    """Filter testset questions by doc_id."""
    path = _build_testset_jsonl(tmp_path)
    dataset = TestsetDataset()
    questions = dataset.load({"input": str(path), "filter_doc": "doc2"})
    assert len(questions) == 1
    assert questions[0].doc_id == "doc2"


def test_testset_missing_input_raises() -> None:
    """Raise when input path is not provided."""
    dataset = TestsetDataset()
    with pytest.raises(ValueError, match="requires an 'input' option"):
        dataset.load({})


def test_testset_missing_file_raises(tmp_path: Path) -> None:
    """Raise when testset file is missing."""
    dataset = TestsetDataset()
    with pytest.raises(FileNotFoundError, match="testset file not found"):
        dataset.load({"input": str(tmp_path / "nope.jsonl")})


# --- Deterministic metrics tests ---


def test_deterministic_metrics_retrieval_hit() -> None:
    """Compute retrieval hit when evidence is in retrieved chunks."""
    q = EvalQuestion(
        question_id="q1",
        question="What was Cash?",
        ground_truth="$100",
        answer_type="numeric",
        evidence_chunk_ids=["c1", "c2"],
    )
    metrics = _compute_deterministic_metrics(q, "$100", ["c0", "c1", "c3"])
    assert metrics["retrieval_hit"] == 1.0
    assert metrics["retrieval_recall"] == 0.5


def test_deterministic_metrics_retrieval_miss() -> None:
    """Retrieval hit is 0 when no evidence chunk retrieved."""
    q = EvalQuestion(
        question_id="q1",
        question="Q?",
        ground_truth="$100",
        answer_type="numeric",
        evidence_chunk_ids=["c1"],
    )
    metrics = _compute_deterministic_metrics(q, "$50", ["c99"])
    assert metrics["retrieval_hit"] == 0.0
    assert metrics["retrieval_recall"] == 0.0


def test_deterministic_metrics_numeric_match() -> None:
    """Numeric match tolerates formatting differences."""
    q = EvalQuestion(
        question_id="q1",
        question="Q?",
        ground_truth="$4,431,280",
        answer_type="numeric",
    )
    metrics = _compute_deterministic_metrics(q, "The value was 4431280 dollars.", [])
    assert metrics["numeric_match"] == 1.0


def test_deterministic_metrics_no_evidence_skips_retrieval() -> None:
    """Questions without evidence_chunk_ids omit retrieval metrics."""
    q = EvalQuestion(
        question_id="q1",
        question="Q?",
        ground_truth="answer",
        evidence_chunk_ids=[],
    )
    metrics = _compute_deterministic_metrics(q, "answer", ["c1"])
    assert "retrieval_hit" not in metrics
    assert "retrieval_recall" not in metrics


def test_extract_number_handles_formatting() -> None:
    """Extract number from various text formats."""
    assert _extract_number("$4,431,280") == 4431280.0
    assert _extract_number("about 3.5 million") == 3.5
    assert _extract_number("no number here") is None


def test_numeric_match_accepts_multiple_numbers() -> None:
    """Numeric match finds gold value among multiple numbers in answer."""
    assert _numeric_match("$100", "Revenue was $50 and expenses $100.") == 1.0
    assert _numeric_match("$100", "Revenue was $50.") == 0.0


# --- Rank-aware retrieval metrics (M1, M2, M3) ---


def test_first_evidence_rank_and_mrr_at_rank_1() -> None:
    """Evidence at rank 1 gives MRR=1.0 and first_evidence_rank=1."""
    q = EvalQuestion(
        question_id="q1",
        question="Q?",
        ground_truth="a",
        evidence_chunk_ids=["c1"],
    )
    metrics = _compute_deterministic_metrics(q, "a", ["c1", "c2", "c3"])
    assert metrics["first_evidence_rank"] == 1
    assert metrics["mrr_at_10"] == 1.0


def test_first_evidence_rank_buried_at_rank_8() -> None:
    """Trace-2 shape: primary source at rank 8 → MRR=0.125."""
    q = EvalQuestion(
        question_id="q1",
        question="Q?",
        ground_truth="a",
        evidence_chunk_ids=["c12"],
    )
    retrieved = ["c85", "c84", "c106", "c105", "c108", "c6", "c103", "c12", "c87", "c86"]
    metrics = _compute_deterministic_metrics(q, "a", retrieved)
    assert metrics["first_evidence_rank"] == 8
    assert metrics["mrr_at_10"] == 0.125


def test_first_evidence_rank_miss_is_none() -> None:
    """No evidence retrieved → first_evidence_rank=None, mrr=0."""
    q = EvalQuestion(
        question_id="q1",
        question="Q?",
        ground_truth="a",
        evidence_chunk_ids=["c1"],
    )
    metrics = _compute_deterministic_metrics(q, "a", ["c99", "c98"])
    assert metrics["first_evidence_rank"] is None
    assert metrics["mrr_at_10"] == 0.0


def test_mrr_at_10_caps_at_rank_10() -> None:
    """A hit at rank 11 must score 0 — MRR@10 only sees the top-10 prefix."""
    q = EvalQuestion(
        question_id="q1",
        question="Q?",
        ground_truth="a",
        evidence_chunk_ids=["c-gold"],
    )
    retrieved = [f"c{i}" for i in range(10)] + ["c-gold", "c12"]
    metrics = _compute_deterministic_metrics(q, "a", retrieved)
    assert metrics["mrr_at_10"] == 0.0
    # The legacy first_evidence_rank is also capped at 10 now.
    assert metrics["first_evidence_rank"] is None


def test_recall_at_10_default_only() -> None:
    """Default behaviour: only Recall@10 is computed; Recall@20 is opt-in."""
    q = EvalQuestion(
        question_id="q1",
        question="Q?",
        ground_truth="a",
        evidence_chunk_ids=["c1", "c2", "c3", "c4"],
    )
    retrieved = ["x0", "x1", "x2", "x3", "c1", "x4", "x5", "c2", "x6", "x7"] + [
        "x8",
        "x9",
        "x10",
        "x11",
        "c3",
        "x12",
        "x13",
        "c4",
        "x14",
        "x15",
    ]
    metrics = _compute_deterministic_metrics(q, "a", retrieved)
    # @10 captures c1, c2 → 2/4 = 0.5. R@20 not requested → not present.
    assert metrics["recall_at_10"] == 0.5
    assert "recall_at_20" not in metrics


def test_recall_at_k_opt_in_list() -> None:
    """Custom recall_ks computes one recall_at_<k> per cutoff."""
    q = EvalQuestion(
        question_id="q1",
        question="Q?",
        ground_truth="a",
        evidence_chunk_ids=["c1", "c2", "c3", "c4"],
    )
    retrieved = ["x0", "x1", "x2", "x3", "c1", "x4", "x5", "c2", "x6", "x7"] + [
        "x8",
        "x9",
        "x10",
        "x11",
        "c3",
        "x12",
        "x13",
        "c4",
        "x14",
        "x15",
    ]
    metrics = _compute_deterministic_metrics(q, "a", retrieved, recall_ks=[5, 10, 20])
    assert metrics["recall_at_5"] == 0.25  # c1 only
    assert metrics["recall_at_10"] == 0.5  # c1, c2
    assert metrics["recall_at_20"] == 1.0  # all four


def test_recall_at_20_when_fewer_than_20_retrieved() -> None:
    """Short retrieved list → R@20 caps at recall over what was returned."""
    q = EvalQuestion(
        question_id="q1",
        question="Q?",
        ground_truth="a",
        evidence_chunk_ids=["c1", "c2"],
    )
    metrics = _compute_deterministic_metrics(
        q,
        "a",
        ["c1", "x1", "x2"],
        recall_ks=[10, 20],  # only 3 retrieved
    )
    assert metrics["recall_at_10"] == 0.5
    assert metrics["recall_at_20"] == 0.5


def test_top_k_redundancy_parents_and_children() -> None:
    """Family-keyed dedup: parent + child + orphan = 2 distinct in 3 slots."""
    q = EvalQuestion(question_id="q1", question="Q?", ground_truth="a", evidence_chunk_ids=[])
    # families: ["fam-A", "fam-A", "fam-B"] — 2 distinct families of 3 slots → 1 - 2/3
    metrics = _compute_deterministic_metrics(
        q, "a", ["c1", "c2", "c3"], retrieved_family_ids=["fam-A", "fam-A", "fam-B"]
    )
    assert round(metrics["top_k_redundancy"], 3) == round(1.0 - 2 / 3, 3)


def test_top_k_redundancy_all_distinct() -> None:
    """No duplicates → redundancy 0."""
    q = EvalQuestion(question_id="q1", question="Q?", ground_truth="a", evidence_chunk_ids=[])
    metrics = _compute_deterministic_metrics(
        q, "a", ["c1", "c2"], retrieved_family_ids=["fam-A", "fam-B"]
    )
    assert metrics["top_k_redundancy"] == 0.0


def testfamily_key_uses_parent_id_when_present() -> None:
    """Child chunks resolve to their parent's ID for family grouping."""
    child = {"chunk_id": "doc:chunk:108", "parent_chunk_id": "doc:chunk:107"}
    parent = {"chunk_id": "doc:chunk:107", "parent_chunk_id": None}
    orphan = {"chunk_id": "doc:chunk:5"}
    assert family_key(child) == "doc:chunk:107"
    assert family_key(parent) == "doc:chunk:107"
    assert family_key(orphan) == "doc:chunk:5"


def test_count_context_chars_sums_and_means_content() -> None:
    """count_context_chars sums len(content) and rounds the mean."""
    chunks = [
        {"content": "a" * 100},
        {"content": "b" * 200},
        {"content": "c" * 300},
    ]
    total, mean = count_context_chars(chunks)
    assert total == 600
    assert mean == 200


def test_count_context_chars_empty_and_missing_content() -> None:
    """Empty list → (0, 0); missing/None content treated as empty string."""
    assert count_context_chars([]) == (0, 0)

    chunks = [{"content": None}, {}, {"content": "abc"}]
    total, mean = count_context_chars(chunks)
    assert total == 3
    assert mean == 1


def test_aggregate_context_metrics_emits_mean_p50_p95() -> None:
    """Context aggregator mirrors the latency one: mean / p50 / p95."""
    records = [
        {"context": {"chars_total": 500, "chars_mean": 250, "chunks_retrieved": 2}},
        {"context": {"chars_total": 1000, "chars_mean": 500, "chunks_retrieved": 2}},
        {"context": {"chars_total": 1500, "chars_mean": 750, "chunks_retrieved": 2}},
    ]
    agg = _aggregate_context_metrics(records)
    assert agg["context.chars_total.mean"] == 1000.0
    assert agg["context.chars_total.p50"] == 1000.0
    # p95 of [500,1000,1500] with linear interp at idx 1.9 = 1000 + 0.9*500 = 1450
    assert agg["context.chars_total.p95"] == 1450.0
    assert agg["context.chars_mean.mean"] == 500.0
    assert agg["context.chunks_retrieved.mean"] == 2.0


def test_aggregate_context_metrics_handles_missing_context_block() -> None:
    """Records without a context block are skipped, not treated as zero."""
    records = [
        {"context": {"chars_total": 800, "chars_mean": 400, "chunks_retrieved": 2}},
        {},  # legacy record from a pre-feature run
    ]
    agg = _aggregate_context_metrics(records)
    assert agg["context.chars_total.mean"] == 800.0


def test_aggregate_context_metrics_empty_records() -> None:
    """Empty input → empty dict, not a KeyError."""
    assert _aggregate_context_metrics([]) == {}


def test_aggregate_rank_metric_reports_percentiles_not_mean() -> None:
    """first_evidence_rank aggregates as p50/p95/mean, not a single mean."""
    records = [
        {"deterministic": {"first_evidence_rank": 1, "retrieval_hit": 1.0}},
        {"deterministic": {"first_evidence_rank": 2, "retrieval_hit": 1.0}},
        {"deterministic": {"first_evidence_rank": 8, "retrieval_hit": 1.0}},
        {"deterministic": {"first_evidence_rank": None, "retrieval_hit": 0.0}},
    ]
    aggregated = _aggregate_deterministic_metrics(records)
    # rank metric → percentile keys, mean key (over non-null ranks)
    assert aggregated["deterministic.first_evidence_rank.p50"] == 2.0
    # p95 of [1, 2, 8] with linear interp at idx 1.9 = 2 + 0.9 * 6 = 7.4
    assert aggregated["deterministic.first_evidence_rank.p95"] == 7.4
    # retrieval_hit stays as plain mean
    assert aggregated["deterministic.retrieval_hit"] == 0.75
    # No plain "first_evidence_rank" key — only the percentile ones
    assert "deterministic.first_evidence_rank" not in aggregated


# --- Per-question error isolation (P0 #1) ---


def _build_eval_app_config() -> AppConfig:
    """Minimal AppConfig sufficient for run_eval_pipeline with mocked builders."""
    return AppConfig(
        pipeline=PipelineConfig(name="test"),
        sources=[SourceConfig(path=Path("dummy.pdf"), doc_id="test")],
        parser=ProviderConfig(provider="unstructured", options={}),
        embedding=ProviderConfig(provider="openai", options={}),
        vector_store=ProviderConfig(provider="chroma", options={}),
        retrieval=RetrievalConfig(provider="simple", options={"top_k": 3}),
        generation=ProviderConfig(provider="openai", options={"model": "gpt-test"}),
    )


@patch("tools.pipelines.eval_run.build_evaluator")
@patch("xrag.pipelines.rag.build_generator")
@patch("xrag.pipelines.rag.build_reranker")
@patch("xrag.pipelines.rag.build_retriever")
@patch("xrag.pipelines.rag.build_vector_store")
@patch("xrag.pipelines.rag.build_embedding")
@patch("xrag.pipelines.rag.build_tracer")
@patch("tools.pipelines.eval_run.build_eval_dataset")
def test_run_eval_pipeline_isolates_per_question_failure(
    mock_build_dataset: MagicMock,
    mock_build_tracer: MagicMock,
    mock_build_emb: MagicMock,
    mock_build_vs: MagicMock,
    mock_build_ret: MagicMock,
    mock_build_rr: MagicMock,
    mock_build_gen: MagicMock,
    mock_build_evaluator: MagicMock,
    tmp_path: Path,
) -> None:
    """A generator failure on one question must NOT crash the whole eval run."""
    questions = [
        EvalQuestion(
            question_id="q-good",
            question="ok question",
            ground_truth="answer",
            doc_id="doc1",
            evidence_chunk_ids=[],
        ),
        EvalQuestion(
            question_id="q-bad",
            question="bad question",
            ground_truth="answer",
            doc_id="doc1",
            evidence_chunk_ids=[],
        ),
    ]
    mock_dataset = MagicMock()
    mock_dataset.load.return_value = questions
    mock_build_dataset.return_value = mock_dataset

    from xrag.core.embedding.base import BaseEmbedding
    from xrag.core.generation.base import BaseGenerator
    from xrag.core.retrieval.base import BaseRetriever
    from xrag.core.tracing.base import BaseTracer
    from xrag.core.vector_store.base import BaseVectorStore

    tracer = MagicMock(spec=BaseTracer)
    tracer.get_callbacks.return_value = []
    mock_build_tracer.return_value = tracer
    mock_build_emb.return_value = MagicMock(spec=BaseEmbedding)
    mock_build_vs.return_value = MagicMock(spec=BaseVectorStore)

    mock_retriever = MagicMock(spec=BaseRetriever)
    mock_retriever.retrieve.return_value = [
        {"chunk_id": "c1", "content": "some content", "score": 0.9}
    ]
    mock_build_ret.return_value = mock_retriever

    mock_generator = MagicMock(spec=BaseGenerator)

    def _generate(question: str, retrieved: list, options: dict) -> dict:
        if question == "bad question":
            raise RuntimeError("boom: simulated provider timeout")
        return {
            "answer": "ok",
            "model": "gpt-test",
            "context_chunk_ids": ["c1"],
        }

    mock_generator.generate.side_effect = _generate
    mock_build_gen.return_value = mock_generator

    config = _build_eval_app_config()
    eval_dataset_config = ProviderConfig(provider="testset", options={})

    output_dir = tmp_path / "eval_run"
    # Must not raise — failures are isolated to per-question records.
    result = run_eval_pipeline(
        config=config,
        eval_dataset_config=eval_dataset_config,
        output_dir=output_dir,
        full_eval=False,
    )

    per_question_path = output_dir / "per_question.jsonl"
    assert per_question_path.exists()
    records = [json.loads(line) for line in per_question_path.read_text().splitlines()]
    assert len(records) == 2

    bad = next(r for r in records if r["question_id"] == "q-bad")
    assert "error" in bad
    assert bad["error"]["type"] == "RuntimeError"
    assert "boom" in bad["error"]["message"]

    good = next(r for r in records if r["question_id"] == "q-good")
    assert "error" not in good
    assert good["answer"] == "ok"

    assert result.question_count == 2
