from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.pipelines.eval_run import _load_benchmark_questions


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


def test_load_benchmark_questions_all(tmp_path: Path) -> None:
    """Load all FinanceBench questions without filter."""
    dataset_root = _build_financebench_jsonl(tmp_path)
    questions = _load_benchmark_questions(dataset_root, "financebench", filter_doc=None)
    assert len(questions) == 3


def test_load_benchmark_questions_filter_doc(tmp_path: Path) -> None:
    """Filter FinanceBench questions by doc_name."""
    dataset_root = _build_financebench_jsonl(tmp_path)
    questions = _load_benchmark_questions(dataset_root, "financebench", filter_doc="AMD_2022_10K")
    assert len(questions) == 2
    assert all(q["doc_name"] == "AMD_2022_10K" for q in questions)


def test_load_benchmark_questions_filter_no_match(tmp_path: Path) -> None:
    """Return empty list when filter_doc matches no questions."""
    dataset_root = _build_financebench_jsonl(tmp_path)
    questions = _load_benchmark_questions(
        dataset_root, "financebench", filter_doc="NONEXISTENT_DOC"
    )
    assert len(questions) == 0


def test_load_benchmark_questions_unsupported_dataset(tmp_path: Path) -> None:
    """Raise error for unsupported dataset names."""
    with pytest.raises(ValueError, match="unsupported eval dataset"):
        _load_benchmark_questions(tmp_path, "unknown_dataset", filter_doc=None)


def test_load_benchmark_questions_missing_file(tmp_path: Path) -> None:
    """Raise FileNotFoundError when data file is missing."""
    with pytest.raises(FileNotFoundError, match="FinanceBench data not found"):
        _load_benchmark_questions(tmp_path, "financebench", filter_doc=None)
