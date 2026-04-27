from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from typer.testing import CliRunner

from tools.pipelines.dataset_peek import peek_datasets
from xrag.cli import app


def test_peek_datasets_summarizes_supported_datasets(tmp_path: Path) -> None:
    """Summarize supported local datasets with sample previews."""
    dataset_root = tmp_path / "datasets"
    _write_financebench_fixture(dataset_root)
    _write_t2_ragbench_fixture(dataset_root)
    _write_finder_fixture(dataset_root)

    result = peek_datasets(dataset_root=dataset_root, dataset_name="all", samples=1)

    assert result["requested_dataset"] == "all"
    assert result["datasets"]["financebench"]["row_count"] == 2
    assert result["datasets"]["t2-ragbench"]["total_row_count"] == 1
    assert result["datasets"]["finder"]["row_count"] == 2
    assert result["datasets"]["finder"]["html_file_count"] == 2
    assert result["datasets"]["finder"]["sample_10k_files"] == ["10k/ABC.html"]
    assert result["datasets"]["finder"]["sample_rows"][0]["_id"] == "finder-1"


def test_dataset_peek_command_prints_pretty_json(tmp_path: Path) -> None:
    """Print pretty JSON for one requested dataset."""
    dataset_root = tmp_path / "datasets"
    _write_financebench_fixture(dataset_root)

    runner = CliRunner()
    command_result = runner.invoke(
        app,
        [
            "dataset",
            "peek",
            "--dataset",
            "financebench",
            "--root",
            str(dataset_root),
            "--samples",
            "1",
            "--pretty",
        ],
    )

    assert command_result.exit_code == 0
    payload = json.loads(command_result.stdout)
    sample_row = payload["datasets"]["financebench"]["sample_rows"][0]
    assert payload["requested_dataset"] == "financebench"
    assert sample_row["company"] == "Acme Corp"
    assert sample_row["answer"] == "$123.00"


def _write_financebench_fixture(dataset_root: Path) -> None:
    """Create a minimal FinanceBench fixture.

    Args:
        dataset_root: Root test dataset directory.
    """
    financebench_dir = dataset_root / "financebench"
    financebench_dir.mkdir(parents=True)
    rows = [
        {
            "financebench_id": "fb-1",
            "company": "Acme Corp",
            "doc_name": "Acme_2024_10K",
            "doc_period": 2024,
            "question": "What was revenue?",
            "answer": "$123.00",
            "evidence": [{"evidence_text": "Revenue was $123.00 in fiscal year 2024."}],
        },
        {
            "financebench_id": "fb-2",
            "company": "Bravo Inc",
            "doc_name": "Bravo_2024_10K",
            "doc_period": 2024,
            "question": "What was net income?",
            "answer": "$77.00",
            "evidence": [{"evidence_text": "Net income was $77.00."}],
        },
    ]
    _write_jsonl(financebench_dir / "financebench_merged.jsonl", rows)


def _write_t2_ragbench_fixture(dataset_root: Path) -> None:
    """Create a minimal T2-RAGBench fixture.

    Args:
        dataset_root: Root test dataset directory.
    """
    t2_dir = dataset_root / "t2-ragbench" / "data" / "ConvFinQA"
    t2_dir.mkdir(parents=True)
    rows = [
        {
            "id": "convfinqa_1",
            "company_name": "Acme Corp",
            "company_symbol": "ACME",
            "report_year": "2024",
            "page_number": "12",
            "file_name": "pdf/ACME/2024/page_12.pdf",
            "question": "What was operating income?",
            "original_answer": "456",
            "context": "Operating income was 456 for the period.",
        }
    ]
    _write_jsonl(t2_dir / "turn_0.jsonl", rows)


def _write_finder_fixture(dataset_root: Path) -> None:
    """Create a minimal FinDER fixture.

    Args:
        dataset_root: Root test dataset directory.
    """
    finder_dir = dataset_root / "finder"
    (finder_dir / "data").mkdir(parents=True)
    table = pa.table(
        {
            "_id": ["finder-1", "finder-2"],
            "text": ["Question one", "Question two"],
            "reasoning": [True, False],
            "category": ["Financials", "Company overview"],
            "references": [["Ref one"], ["Ref two"]],
            "answer": ["Answer one", "Answer two"],
            "type": ["Subtract", "Lookup"],
        }
    )
    pq.write_table(table, finder_dir / "data" / "train-00000-of-00001.parquet")

    with zipfile.ZipFile(finder_dir / "10-k.zip", mode="w") as archive:
        archive.writestr("10k/ABC.html", "<html>ABC</html>")
        archive.writestr("10k/XYZ.html", "<html>XYZ</html>")
        archive.writestr("__MACOSX/10k/._ABC.html", "ignored")


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    """Write rows to JSONL.

    Args:
        path: Output file path.
        rows: JSON-serializable rows.
    """
    with path.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row))
            handle.write("\n")
