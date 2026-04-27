from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

from xrag.config.settings import get_settings


def peek_datasets(
    dataset_root: Path,
    dataset_name: str,
    samples: int,
) -> dict[str, Any]:
    """Inspect one or more local benchmark datasets.

    Args:
        dataset_root: Root directory containing downloaded datasets.
        dataset_name: Dataset selector. Use one dataset name or ``all``.
        samples: Number of sample rows or files to include.

    Returns:
        A JSON-serializable summary of the requested dataset view.
    """
    normalized_name = dataset_name.strip().lower()
    available = ("financebench", "t2-ragbench", "finder")
    selected = available if normalized_name == "all" else (normalized_name,)

    summaries: dict[str, Any] = {}
    for name in selected:
        if name not in available:
            raise ValueError(
                f"unsupported dataset '{dataset_name}'. Choose from: {', '.join(available)}, all"
            )
        summaries[name] = _peek_one_dataset(
            dataset_root=dataset_root,
            dataset_name=name,
            samples=samples,
        )

    return {
        "dataset_root": str(dataset_root),
        "requested_dataset": normalized_name,
        "samples": samples,
        "datasets": summaries,
    }


def _peek_one_dataset(dataset_root: Path, dataset_name: str, samples: int) -> dict[str, Any]:
    """Inspect one dataset under the dataset root.

    Args:
        dataset_root: Root directory containing downloaded datasets.
        dataset_name: Canonical local dataset directory name.
        samples: Number of sample rows or files to include.

    Returns:
        A JSON-serializable summary for one dataset.
    """
    dataset_dir = dataset_root / dataset_name
    if not dataset_dir.exists():
        raise FileNotFoundError(f"dataset directory does not exist: {dataset_dir}")

    if dataset_name == "financebench":
        return _peek_financebench(dataset_dir=dataset_dir, samples=samples)
    if dataset_name == "t2-ragbench":
        return _peek_t2_ragbench(dataset_dir=dataset_dir, samples=samples)
    if dataset_name == "finder":
        return _peek_finder(dataset_dir=dataset_dir, samples=samples)
    raise ValueError(f"unsupported dataset '{dataset_name}'")


def _peek_financebench(dataset_dir: Path, samples: int) -> dict[str, Any]:
    """Inspect FinanceBench JSONL samples.

    Args:
        dataset_dir: Local dataset directory.
        samples: Number of sample rows to include.

    Returns:
        Summary data for FinanceBench.
    """
    data_path = dataset_dir / "financebench_merged.jsonl"
    row_count, sample_rows, first_row = _read_jsonl_samples(data_path=data_path, samples=samples)
    return {
        "format": "jsonl",
        "path": str(data_path),
        "row_count": row_count,
        "columns": sorted(first_row.keys()),
        "sample_rows": [_summarize_financebench_row(row=row) for row in sample_rows],
    }


def _peek_t2_rag_bench_file(data_path: Path, samples: int) -> dict[str, Any]:
    """Inspect one T2-RAGBench JSONL file.

    Args:
        data_path: JSONL file path.
        samples: Number of sample rows to include.

    Returns:
        Summary data for one T2-RAGBench file.
    """
    row_count, sample_rows, first_row = _read_jsonl_samples(data_path=data_path, samples=samples)
    return {
        "format": "jsonl",
        "path": str(data_path),
        "row_count": row_count,
        "columns": sorted(first_row.keys()),
        "sample_rows": [_summarize_t2_ragbench_row(row=row) for row in sample_rows],
    }


def _peek_t2_ragbench(dataset_dir: Path, samples: int) -> dict[str, Any]:
    """Inspect T2-RAGBench JSONL samples.

    Args:
        dataset_dir: Local dataset directory.
        samples: Number of sample rows to include.

    Returns:
        Summary data for T2-RAGBench.
    """
    data_paths = sorted(dataset_dir.glob("data/*/turn_*.jsonl"))
    if not data_paths:
        raise FileNotFoundError(f"no JSONL files found under {dataset_dir}")

    per_file = {
        data_path.relative_to(dataset_dir).as_posix(): _peek_t2_rag_bench_file(
            data_path=data_path,
            samples=samples,
        )
        for data_path in data_paths
    }
    total_rows = sum(file_summary["row_count"] for file_summary in per_file.values())
    return {
        "file_count": len(data_paths),
        "total_row_count": total_rows,
        "files": per_file,
    }


def _peek_finder(dataset_dir: Path, samples: int) -> dict[str, Any]:
    """Inspect FinDER parquet labels and bundled 10-K assets.

    Args:
        dataset_dir: Local dataset directory.
        samples: Number of sample assets to include.

    Returns:
        Summary data for FinDER.
    """
    parquet_path = dataset_dir / "data" / "train-00000-of-00001.parquet"
    zip_path = dataset_dir / "10-k.zip"
    row_count, sample_rows, columns = _read_finder_parquet(
        parquet_path=parquet_path,
        samples=samples,
    )
    sample_html_files: list[str] = []
    html_file_count = 0
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as archive:
            html_names = [
                name
                for name in archive.namelist()
                if name.lower().endswith(".html") and "__macosx" not in name.lower()
            ]
            html_file_count = len(html_names)
            sample_html_files = html_names[:samples]

    return {
        "format": "parquet+zip",
        "parquet_path": str(parquet_path),
        "parquet_size_bytes": parquet_path.stat().st_size if parquet_path.exists() else None,
        "row_count": row_count,
        "columns": columns,
        "sample_rows": [_summarize_finder_row(row=row) for row in sample_rows],
        "zip_path": str(zip_path),
        "zip_size_bytes": zip_path.stat().st_size if zip_path.exists() else None,
        "sample_10k_files": sample_html_files,
        "html_file_count": html_file_count,
    }


def _read_finder_parquet(
    parquet_path: Path,
    samples: int,
) -> tuple[int, list[dict[str, Any]], list[str]]:
    """Read FinDER parquet rows and schema.

    Args:
        parquet_path: Parquet file path.
        samples: Number of rows to retain.

    Returns:
        Row count, sample rows, and ordered column names.
    """
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow is required to inspect FinDER parquet rows") from exc

    table = pq.read_table(parquet_path)
    sample_rows = table.slice(0, samples).to_pylist()
    return table.num_rows, sample_rows, table.column_names


def _read_jsonl_samples(
    data_path: Path,
    samples: int,
) -> tuple[int, list[dict[str, Any]], dict[str, Any]]:
    """Read JSONL row count and a few sample rows.

    Args:
        data_path: JSONL file path.
        samples: Number of rows to retain.

    Returns:
        Tuple of total row count, sample rows, and the first row.
    """
    sample_rows: list[dict[str, Any]] = []
    first_row: dict[str, Any] | None = None
    row_count = 0

    with data_path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if first_row is None:
                first_row = row
            if len(sample_rows) < samples:
                sample_rows.append(row)
            row_count += 1

    if first_row is None:
        raise ValueError(f"dataset file is empty: {data_path}")
    return row_count, sample_rows, first_row


def _truncate_text(value: str, limit: int | None = None) -> str:
    """Trim long text fields for terminal-friendly output.

    Args:
        value: Input text.
        limit: Maximum output length. Defaults to ``peek_truncate_chars`` setting.

    Returns:
        Possibly truncated text.
    """
    if limit is None:
        limit = get_settings().peek_truncate_chars
    normalized = " ".join(value.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def _summarize_financebench_row(row: dict[str, Any]) -> dict[str, Any]:
    """Reduce a FinanceBench row to the most useful preview fields.

    Args:
        row: Parsed FinanceBench JSONL row.

    Returns:
        Compact preview payload.
    """
    evidence = row.get("evidence", [])
    first_evidence = evidence[0]["evidence_text"] if evidence else ""
    return {
        "financebench_id": row.get("financebench_id"),
        "company": row.get("company"),
        "doc_name": row.get("doc_name"),
        "doc_period": row.get("doc_period"),
        "question": row.get("question"),
        "answer": row.get("answer"),
        "evidence_count": len(evidence),
        "first_evidence_preview": _truncate_text(first_evidence),
    }


def _summarize_t2_ragbench_row(row: dict[str, Any]) -> dict[str, Any]:
    """Reduce a T2-RAGBench row to the most useful preview fields.

    Args:
        row: Parsed T2-RAGBench JSONL row.

    Returns:
        Compact preview payload.
    """
    return {
        "id": row.get("id"),
        "company_name": row.get("company_name"),
        "company_symbol": row.get("company_symbol"),
        "report_year": row.get("report_year"),
        "page_number": row.get("page_number"),
        "file_name": row.get("file_name"),
        "question": row.get("question"),
        "answer": row.get("original_answer"),
        "context_preview": _truncate_text(row.get("context", "")),
    }


def _summarize_finder_row(row: dict[str, Any]) -> dict[str, Any]:
    """Reduce a FinDER row to the most useful preview fields.

    Args:
        row: Parsed FinDER parquet row.

    Returns:
        Compact preview payload.
    """
    references = row.get("references", [])
    first_reference = references[0] if references else ""
    return {
        "_id": row.get("_id"),
        "category": row.get("category"),
        "type": row.get("type"),
        "reasoning": row.get("reasoning"),
        "text": row.get("text"),
        "answer_preview": _truncate_text(str(row.get("answer", ""))),
        "reference_count": len(references),
        "first_reference_preview": _truncate_text(first_reference),
    }
