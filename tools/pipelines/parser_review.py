from __future__ import annotations

import json
from pathlib import Path

from xrag.models.result import ReviewResult

# `unstructured` is gated behind the `[parser-unstructured]` extra; imports
# live inside the function body so the module imports cleanly without it.


def run_parser_review_pipeline(
    input_path: Path,
    output_format: str,
    output_path: Path | None = None,
) -> ReviewResult:
    """Render saved Unstructured parser output into a reviewable document format.

    Args:
        input_path: Path to a JSON file containing serialized Unstructured elements.
        output_format: Review output format such as ``html``.
        output_path: Optional explicit output path.

    Returns:
        Structured review pipeline result.
    """
    try:
        from unstructured.staging.base import elements_from_dicts
    except ImportError as e:  # pragma: no cover — extras-gating
        raise ImportError(
            "Parser review requires the [parser-unstructured] extra. "
            "Install with `pip install 'xrag[parser-unstructured]'`."
        ) from e

    element_dicts = _load_element_dicts(input_path)
    elements = elements_from_dicts(element_dicts)
    resolved_output_path = _resolve_output_path(
        input_path=input_path,
        output_format=output_format,
        output_path=output_path,
    )
    resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
    no_group_by_page = _should_disable_page_grouping(elements)
    _write_review_file(
        elements=elements,
        output_format=output_format,
        output_path=resolved_output_path,
        no_group_by_page=no_group_by_page,
    )
    return ReviewResult(
        input_path=str(input_path),
        output_path=str(resolved_output_path),
        output_format=output_format,
    )


def _load_element_dicts(input_path: Path) -> list[dict]:
    """Load one document's serialized Unstructured elements from disk.

    Args:
        input_path: Path to the saved parser output JSON file.

    Returns:
        Element dictionaries for a single document.

    Raises:
        ValueError: If the input payload shape is not supported for review.
    """
    payload = json.loads(input_path.read_text())
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        if all(isinstance(value, list) for value in payload.values()):
            if len(payload) != 1:
                raise ValueError(
                    "parser review requires a single-document payload or a single doc_id selection"
                )
            return next(iter(payload.values()))
    raise ValueError("parser review input must be a list of elements or a single-doc mapping")


def _resolve_output_path(
    input_path: Path,
    output_format: str,
    output_path: Path | None,
) -> Path:
    """Resolve the output path for the rendered review file.

    Args:
        input_path: Review input JSON path.
        output_format: Requested output format.
        output_path: Optional explicit output file path.

    Returns:
        Output file path.
    """
    if output_path is not None:
        return output_path
    return input_path.with_suffix(f".{output_format}")


def _write_review_file(
    elements: list,
    output_format: str,
    output_path: Path,
    no_group_by_page: bool,
) -> None:
    """Render elements to the requested format and write to disk.

    Args:
        elements: Reconstructed Unstructured elements.
        output_format: ``html``, ``markdown``/``md``, or ``text``.
        output_path: Destination file path.
        no_group_by_page: Disable page grouping in HTML output.

    Raises:
        ValueError: If the requested output format is not supported.
    """
    try:
        from unstructured.partition.html.convert import elements_to_html
        from unstructured.staging.base import elements_to_md, elements_to_text
    except ImportError as e:  # pragma: no cover — extras-gating
        raise ImportError(
            "Parser review requires the [parser-unstructured] extra. "
            "Install with `pip install 'xrag[parser-unstructured]'`."
        ) from e

    fmt = output_format.lower()
    if fmt == "html":
        content = elements_to_html(elements, no_group_by_page=no_group_by_page)
        output_path.write_text(content, encoding="utf-8")
        return
    if fmt in ("markdown", "md"):
        elements_to_md(elements, filename=str(output_path))
        return
    if fmt in ("text", "txt"):
        elements_to_text(elements, filename=str(output_path))
        return
    raise ValueError(f"unsupported parser review output format: {output_format}")


def _should_disable_page_grouping(elements: list) -> bool:
    """Decide whether HTML review should avoid page grouping.

    Args:
        elements: Reconstructed Unstructured elements.

    Returns:
        ``True`` when any element lacks page metadata and grouped HTML would drop content.
    """
    return any(getattr(element.metadata, "page_number", None) is None for element in elements)
