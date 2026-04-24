from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config.models import ProviderConfig
from src.core.eval_dataset.base import EvalQuestion
from src.core.eval_dataset.factory import build_eval_dataset
from src.core.eval_dataset.financebench import FinanceBenchDataset
from src.core.eval_dataset.testset import TestsetDataset
from src.pipelines.eval_run import (
    _aggregate_deterministic_metrics,
    _compute_deterministic_metrics,
    _extract_number,
    _family_key,
    _numeric_match,
)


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


def test_family_key_uses_parent_id_when_present() -> None:
    """Child chunks resolve to their parent's ID for family grouping."""
    child = {"chunk_id": "doc:chunk:108", "parent_chunk_id": "doc:chunk:107"}
    parent = {"chunk_id": "doc:chunk:107", "parent_chunk_id": None}
    orphan = {"chunk_id": "doc:chunk:5"}
    assert _family_key(child) == "doc:chunk:107"
    assert _family_key(parent) == "doc:chunk:107"
    assert _family_key(orphan) == "doc:chunk:5"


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
