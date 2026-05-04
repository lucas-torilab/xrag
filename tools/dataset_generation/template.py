from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from bs4 import BeautifulSoup

from tools.dataset_generation.base import BaseDatasetGenerator
from xrag.config.settings import get_settings

_PERIOD_PATTERN = re.compile(
    r"(?:January|February|March|April|May|June|July|August|September"
    r"|October|November|December)\s+\d{1,2},\s+\d{4}"
    r"|FY\s*\d{4}"
    r"|\b\d{4}\b"
)

_NUMERIC_PATTERN = re.compile(r"^[\$\s]*[\(\-\u2212]?[\d,]+\.?\d*[\)]?\s*$")

_BALANCE_SHEET_KEYWORDS = {"balance sheet", "financial position"}
_INCOME_KEYWORDS = {"income", "operations", "earnings", "revenue", "cash flow"}


@dataclass
class TableGrid:
    """Structured representation of a parsed HTML table."""

    headers: list[str]
    row_labels: list[str]
    values: list[list[str]]
    header_indices: list[int] = field(default_factory=list)


def parse_table_html(table_html: str) -> TableGrid | None:
    """Parse HTML table into a structured grid.

    Args:
        table_html: Raw HTML table string.

    Returns:
        A TableGrid if the table has at least one header and one data row, else None.
    """
    if not table_html:
        return None

    soup = BeautifulSoup(table_html, "html.parser")
    raw_rows: list[list[str]] = []
    for row in soup.find_all("tr"):
        cells = [cell.get_text(" ", strip=True) for cell in row.find_all(["th", "td"])]
        raw_rows.append(cells)

    if not raw_rows:
        return None

    width = max(len(row) for row in raw_rows)
    rows = [row + [""] * (width - len(row)) for row in raw_rows]

    header_row_idx, first_data_idx = _find_header_boundary(rows)
    if header_row_idx is None or first_data_idx >= len(rows):
        return None

    headers, header_col_indices = _extract_period_headers(rows[header_row_idx])
    if not headers:
        headers, header_col_indices = _fallback_headers(rows[header_row_idx])
    if not headers:
        return None

    value_col_indices = _find_value_columns(rows[first_data_idx:], header_col_indices)
    if not value_col_indices:
        value_col_indices = header_col_indices

    row_labels: list[str] = []
    values: list[list[str]] = []

    for row in rows[first_data_idx:]:
        label = _row_label(row)
        if not label:
            continue
        if _is_structural_row(label, row, value_col_indices):
            continue
        row_values = [row[col_idx] if col_idx < len(row) else "" for col_idx in value_col_indices]
        if not any(v.strip() for v in row_values):
            continue
        row_labels.append(label)
        values.append(row_values)

    if not row_labels:
        return None

    return TableGrid(
        headers=headers,
        row_labels=row_labels,
        values=values,
        header_indices=header_col_indices,
    )


def _find_header_boundary(rows: list[list[str]]) -> tuple[int | None, int]:
    """Find the header row index and the first data row index."""
    for idx, row in enumerate(rows):
        period_cells = {
            cell.strip() for cell in row if cell.strip() and _PERIOD_PATTERN.search(cell)
        }
        if not period_cells:
            continue
        non_period_numeric = any(
            _is_numeric(cell) for cell in row if cell.strip() and cell.strip() not in period_cells
        )
        if not non_period_numeric:
            data_start = idx + 1
            while data_start < len(rows) and not any(
                _is_numeric(cell) for cell in rows[data_start] if cell.strip()
            ):
                data_start += 1
            return idx, data_start
    return None, len(rows)


def _extract_period_headers(header_row: list[str]) -> tuple[list[str], list[int]]:
    """Extract deduplicated period headers and their column indices."""
    seen: dict[str, int] = {}
    headers: list[str] = []
    indices: list[int] = []

    for idx, cell in enumerate(header_row):
        text = cell.strip()
        if not text:
            continue
        if not _PERIOD_PATTERN.search(text):
            continue
        if text in seen:
            seen[text] = idx
        else:
            seen[text] = idx
            headers.append(text)

    for header in headers:
        indices.append(seen[header])

    return headers, indices


def _fallback_headers(header_row: list[str]) -> tuple[list[str], list[int]]:
    """Fallback: use non-empty header cells as column headers."""
    headers: list[str] = []
    indices: list[int] = []
    for idx, cell in enumerate(header_row):
        text = cell.strip()
        if text and not _is_numeric(text):
            if text not in headers:
                headers.append(text)
                indices.append(idx)
    if len(headers) < 2:
        return [], []
    return headers[1:], indices[1:]


def _find_value_columns(data_rows: list[list[str]], header_col_indices: list[int]) -> list[int]:
    """Refine column indices by finding where numeric values actually appear.

    For tables with duplicated header columns, the numeric value may be offset
    from the header position. Scan data rows to find the best column for each header.
    """
    if not data_rows or not header_col_indices:
        return header_col_indices

    best_indices: list[int] = []
    for h_idx in header_col_indices:
        candidates = range(max(0, h_idx - 2), min(len(data_rows[0]), h_idx + 3))
        best_col = h_idx
        # Seed from the header's own column so a neighbour only wins when it is
        # strictly denser — prevents equal-density adjacent columns (e.g. two
        # year columns with the same row count) from collapsing to the same col.
        best_count = sum(1 for row in data_rows if h_idx < len(row) and _is_numeric(row[h_idx]))
        for col in candidates:
            if col == h_idx:
                continue
            count = sum(1 for row in data_rows if col < len(row) and _is_numeric(row[col]))
            if count > best_count:
                best_count = count
                best_col = col
        best_indices.append(best_col)

    return best_indices


def _row_label(row: list[str]) -> str:
    """Extract the row label from the first non-empty cell."""
    for cell in row:
        text = cell.strip()
        if text and not _is_numeric(text) and text not in ("$", "US$"):
            return text
    return ""


def _is_structural_row(label: str, row: list[str], value_cols: list[int]) -> bool:
    """Check if a row is a structural sub-header rather than a data row."""
    if label.endswith(":"):
        return True
    has_any_value = any(
        col < len(row) and row[col].strip() and _is_numeric(row[col]) for col in value_cols
    )
    return not has_any_value


def _is_numeric(text: str) -> bool:
    """Check if text looks like a numeric financial value."""
    text = text.strip()
    if not text or text in ("-", "\u2014", "\u2013", "\u2212"):
        return False
    return bool(_NUMERIC_PATTERN.match(text))


def _parse_numeric(text: str) -> float | None:
    """Parse a financial numeric string into a float.

    Args:
        text: Raw cell value like "$4,431,280" or "(317,662)".

    Returns:
        Parsed float value, or None if unparseable.
    """
    text = text.strip()
    if not text or text in ("-", "\u2014", "\u2013", "\u2212"):
        return None
    negative = "(" in text or text.startswith("-") or "\u2212" in text
    cleaned = re.sub(r"[^\d.]", "", text)
    if not cleaned:
        return None
    try:
        value = float(cleaned)
    except ValueError:
        return None
    return -value if negative else value


def _format_answer(cell_value: str) -> str:
    """Format a raw cell value as a human-readable answer.

    Preserves the original table formatting for eval matching.
    """
    text = cell_value.strip()
    if not text:
        return ""
    if "$" in text:
        return text
    if _is_numeric(text):
        return f"${text}" if "(" not in text else f"$({text.strip('()')})"
    return text


def _period_preposition(heading_path: list[str]) -> str:
    """Return 'as of' for balance sheets, 'for' for income statements."""
    joined = " ".join(heading_path).lower()
    if any(kw in joined for kw in _BALANCE_SHEET_KEYWORDS):
        return "as of"
    if any(kw in joined for kw in _INCOME_KEYWORDS):
        return "for the period ended"
    return "as of"


def _generate_exact_value_questions(
    grid: TableGrid, chunk: dict[str, Any], heading_path: list[str]
) -> list[dict[str, Any]]:
    """Generate exact value lookup questions."""
    preposition = _period_preposition(heading_path)
    questions: list[dict[str, Any]] = []

    for row_idx, label in enumerate(grid.row_labels):
        for col_idx, period in enumerate(grid.headers):
            cell = grid.values[row_idx][col_idx] if col_idx < len(grid.values[row_idx]) else ""
            if not _is_numeric(cell):
                continue
            answer = _format_answer(cell)
            questions.append(
                {
                    "question": f"What was {label} {preposition} {period}?",
                    "answer": answer,
                    "answer_type": "numeric",
                    "reasoning_type": "single_hop_table",
                    "difficulty": "easy",
                }
            )

    return questions


def _generate_comparison_questions(
    grid: TableGrid, chunk: dict[str, Any], heading_path: list[str]
) -> list[dict[str, Any]]:
    """Generate period comparison questions."""
    if len(grid.headers) < 2:
        return []

    questions: list[dict[str, Any]] = []
    for row_idx, label in enumerate(grid.row_labels):
        row_vals = grid.values[row_idx]
        for i in range(len(grid.headers) - 1):
            j = i + 1
            val_a = row_vals[i] if i < len(row_vals) else ""
            val_b = row_vals[j] if j < len(row_vals) else ""
            num_a = _parse_numeric(val_a)
            num_b = _parse_numeric(val_b)
            if num_a is None or num_b is None:
                continue
            if num_a > num_b:
                answer = grid.headers[i]
            elif num_b > num_a:
                answer = grid.headers[j]
            else:
                answer = "They were equal"
            questions.append(
                {
                    "question": (f"Was {label} higher in {grid.headers[i]} or {grid.headers[j]}?"),
                    "answer": answer,
                    "answer_type": "string",
                    "reasoning_type": "table_compare",
                    "difficulty": "easy",
                }
            )

    return questions


def _generate_delta_questions(
    grid: TableGrid, chunk: dict[str, Any], heading_path: list[str]
) -> list[dict[str, Any]]:
    """Generate change-over-time questions."""
    if len(grid.headers) < 2:
        return []

    questions: list[dict[str, Any]] = []
    for row_idx, label in enumerate(grid.row_labels):
        row_vals = grid.values[row_idx]
        for i in range(len(grid.headers) - 1):
            j = i + 1
            val_a = row_vals[i] if i < len(row_vals) else ""
            val_b = row_vals[j] if j < len(row_vals) else ""
            num_a = _parse_numeric(val_a)
            num_b = _parse_numeric(val_b)
            if num_a is None or num_b is None:
                continue
            delta = num_b - num_a
            if delta >= 0:
                answer = f"${delta:,.0f}"
            else:
                answer = f"$({abs(delta):,.0f})"
            questions.append(
                {
                    "question": (
                        f"How much did {label} change from {grid.headers[i]} to {grid.headers[j]}?"
                    ),
                    "answer": answer,
                    "answer_type": "numeric",
                    "reasoning_type": "table_delta",
                    "difficulty": "medium",
                }
            )

    return questions


def _interleave_by_type(groups: list[list[dict[str, Any]]], n: int) -> list[dict[str, Any]]:
    """Round-robin select up to ``n`` items from multiple question-type groups.

    Ensures every non-empty group contributes before any group gets a second
    slot, so no single question type monopolises the per-chunk budget.

    Args:
        groups: Lists of candidate QA dicts, one per question type.
        n: Maximum number of items to return.

    Returns:
        Up to ``n`` items selected in round-robin order.
    """
    result: list[dict[str, Any]] = []
    queues = [list(g) for g in groups if g]
    while len(result) < n and queues:
        for q in list(queues):
            if len(result) >= n:
                break
            if q:
                result.append(q.pop(0))
            else:
                queues.remove(q)
    return result


def _generate_section_grounding_questions(
    chunk: dict[str, Any], heading_path: list[str]
) -> list[dict[str, Any]]:
    """Generate section grounding questions."""
    if not heading_path:
        return []

    grid = parse_table_html(chunk.get("table_html", ""))
    if grid is None or not grid.row_labels:
        return []

    section_name = " > ".join(heading_path)
    label = grid.row_labels[0]

    return [
        {
            "question": f"Which section reports {label}?",
            "answer": section_name,
            "answer_type": "string",
            "reasoning_type": "section_grounding",
            "difficulty": "easy",
        }
    ]


def _validate_examples(
    examples: list[dict[str, Any]], valid_chunk_ids: set[str]
) -> list[dict[str, Any]]:
    """Validate generated examples with rule-based checks.

    Args:
        examples: Raw generated QA items.
        valid_chunk_ids: Set of valid chunk IDs from the input.

    Returns:
        Examples that passed validation (valid or needs_review).
    """
    validated: list[dict[str, Any]] = []

    for example in examples:
        status = "valid"

        for cid in example.get("evidence_chunk_ids", []):
            if cid not in valid_chunk_ids:
                status = "rejected"
                break

        answer = example.get("answer", "").strip()
        if not answer or answer in ("-", "$-", "$0", "0"):
            status = "rejected"

        if not example.get("question", "").strip():
            status = "rejected"

        if status != "rejected" and example.get("answer_type") == "numeric":
            # Strip common numeric formatting chars including % before checking.
            # Answers like "17%" or "49.6%" are valid numeric answers; only flag
            # when non-numeric prose (letters) survive after stripping.
            cleaned = re.sub(r"[\$,\s\(\)%]", "", answer)
            if cleaned and not re.match(r"^-?\d+\.?\d*$", cleaned):
                status = "needs_review"

        example["metadata"]["validation_status"] = status
        if status != "rejected":
            validated.append(example)

    return validated


def _generate_text_grounding_questions(
    heading_path: list[str],
) -> list[dict[str, Any]]:
    """Generate a section-grounding question from a non-table chunk.

    Requires at least two heading levels so the answer (full path) is not
    trivially the same as the question subject (leaf heading).

    Args:
        heading_path: List of headings from document root to this chunk.

    Returns:
        A single-item list with a section_grounding QA dict, or empty list.
    """
    if len(heading_path) < 2:
        return []
    leaf = heading_path[-1].strip()
    if not leaf or len(leaf) > 80:
        return []
    section_path = " > ".join(h.strip() for h in heading_path)
    return [
        {
            "question": f"Which section covers {leaf!r}?",
            "answer": section_path,
            "answer_type": "string",
            "reasoning_type": "section_grounding",
            "difficulty": "easy",
        }
    ]


class TemplateDatasetGenerator(BaseDatasetGenerator):
    """Deterministic dataset generator using table question templates."""

    def run(self, chunks: list[dict[str, Any]], options: dict[str, Any]) -> list[dict[str, Any]]:
        """Generate QA items from table chunks using deterministic templates.

        Args:
            chunks: Flattened list of chunk dicts.
            options: Provider options. Supports ``max_questions_per_chunk``.

        Returns:
            Validated list of QA example dicts.
        """
        settings = get_settings()
        max_per_chunk = options.get("max_questions_per_chunk", settings.max_questions_per_chunk)
        chunk_ids = {c["chunk_id"] for c in chunks if "chunk_id" in c}

        examples: list[dict[str, Any]] = []
        qa_counter = 0
        # Track (doc_id, leaf_heading) pairs already used for text grounding so
        # sibling sections under the same heading don't produce duplicate Qs.
        seen_text_headings: set[tuple[str, str]] = set()

        for chunk in chunks:
            chunk_type = chunk.get("chunk_type", "")
            heading_path: list[str] = chunk.get("heading_path") or []
            doc_id = chunk.get("doc_id") or "document"

            if chunk_type == "table":
                table_html = chunk.get("table_html")
                if not table_html:
                    continue
                grid = parse_table_html(table_html)
                if grid is None:
                    continue
                selected = _interleave_by_type(
                    [
                        _generate_exact_value_questions(grid, chunk, heading_path),
                        _generate_comparison_questions(grid, chunk, heading_path),
                        _generate_delta_questions(grid, chunk, heading_path),
                        _generate_section_grounding_questions(chunk, heading_path),
                    ],
                    max_per_chunk,
                )
            elif chunk_type in ("section", "text"):
                leaf = heading_path[-1].strip() if heading_path else ""
                key = (doc_id, leaf)
                if not leaf or key in seen_text_headings:
                    continue
                seen_text_headings.add(key)
                selected = _generate_text_grounding_questions(heading_path)
            else:
                continue

            for item in selected:
                qa_counter += 1
                item["example_id"] = f"{doc_id}:qa:{qa_counter:04d}"
                item["doc_id"] = doc_id
                item["chunk_strategy"] = chunk.get("chunk_strategy", "section_table")
                item["evidence_chunk_ids"] = [chunk["chunk_id"]]
                item["evidence_element_ids"] = chunk.get("source_element_ids", [])
                item["page_numbers"] = [chunk["page_number"]] if chunk.get("page_number") else []
                item["metadata"] = {
                    "generator_provider": "template",
                    "source_chunk_types": [chunk_type or "unknown"],
                    "heading_path": heading_path,
                    "validation_status": "valid",
                }
                examples.append(item)

        return _validate_examples(examples, chunk_ids)
