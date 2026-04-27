"""Compare hosted and local DOCX parsing on the same file.

This example runs the parser pipeline twice against one DOCX input:

1. `unstructured` via the hosted Unstructured API
2. `unstructured_local:fast` via the lightweight local path

Use it when you want to sanity-check parser setup, compare raw element
counts, or inspect the saved parser artifacts side by side.

Requirements:
    API parse:
        `UNSTRUCTURED_API_KEY`
    Local parse:
        Base `xrag` install is enough for DOCX.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from xrag.config.models import AppConfig, PipelineConfig, ProviderConfig, SourceConfig
from xrag.pipelines.parser import run_parser_pipeline

DOC_PATH = Path("data/raw/ir_document/F1-file.docx")
ROOT = Path("data/dev/xrag_examples/09_parse_docx_api_vs_local")


def _build_config(*, provider: str, options: dict[str, object]) -> AppConfig:
    return AppConfig(
        pipeline=PipelineConfig(
            name=f"parse_{provider}",
            mode="parser_only",
            artifact_dir=ROOT,
        ),
        sources=[SourceConfig(path=DOC_PATH, doc_id="f1_docx")],
        parser=ProviderConfig(provider=provider, options=options),
    )


def _element_count(raw_outputs_path: Path) -> int:
    payload = json.loads(raw_outputs_path.read_text())
    if isinstance(payload, list):
        return len(payload)
    if isinstance(payload, dict):
        return sum(len(elements) for elements in payload.values() if isinstance(elements, list))
    raise ValueError("unexpected parser output payload shape")


def _run_parse(
    label: str,
    *,
    run_name: str,
    provider: str,
    options: dict[str, object],
) -> None:
    output_dir = ROOT / run_name
    result = run_parser_pipeline(
        config=_build_config(provider=provider, options=options),
        config_path=Path(__file__),
        output_dir=output_dir,
    )
    raw_outputs_path = Path(result.raw_outputs_path)

    print(f"== {label} ==")
    print(f"provider: {provider}")
    print(f"output_dir: {result.output_dir}")
    print(f"raw_outputs: {result.raw_outputs_path}")
    print(f"element_count: {_element_count(raw_outputs_path)}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local-mode",
        default="fast",
        choices=["fast", "hi_res", "ocr_only", "auto"],
        help="Strategy for the local unstructured parser.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)

    if os.getenv("UNSTRUCTURED_API_KEY"):
        _run_parse(
            "API Parse",
            run_name="api_parse",
            provider="unstructured",
            options={},
        )
        print()
    else:
        print("== API Parse ==")
        print("skipped: set UNSTRUCTURED_API_KEY to run the hosted parser")
        print()

    _run_parse(
        "Local Parse",
        run_name="local_parse",
        provider="unstructured_local",
        options={
            "strategy": args.local_mode,
            "workers": 1,
            "infer_table_structure": True,
        },
    )


if __name__ == "__main__":
    main()
