"""Refresh-mode verification: rebuild the MVP3 stack from raw docs on the new chunk schema.

Pipeline:

    1. Clone data/raw/ir_document/*.docx into a fresh _verify-refresh-<TS>/raw/ dir.
    2. Write a derived config that points artifact_dir + Qdrant + sources at the clone.
    3. Run ``rag-cli ingest`` (parser → preprocess → chunk-prepare → enrichment → index).
    4. Run ``rag-cli eval create-dataset`` against the freshly chunked artifact.
    5. Run ``rag-cli eval run`` twice:
         - against the canonical baseline testset (Eval A; strict comparison anchor)
         - against the freshly regenerated testset (Eval B; loose smoke)

Stdout ends with two machine-readable lines so the bash orchestrator can hand
the run dirs to ``compare_eval.py``::

    REFRESH_EVAL_A_DIR=experiments/eval/<...-verify-refresh-a-...>
    REFRESH_EVAL_B_DIR=experiments/eval/<...-verify-refresh-b-...>
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

from scripts.eval.verify_chunk_schema_lib import derive_config, find_ingest_run_dir

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = REPO_ROOT / "configs" / "rag-ir-mvp3-all-docs.yml"
RAW_SOURCE_DIR = REPO_ROOT / "data" / "raw" / "ir_document"
BASELINE_TESTSET = (
    REPO_ROOT
    / "data/dev/ir_document/rag-ir-mvp3-all-docs_20260426T155109Z_0c6211a1/eval/testset.jsonl"
)
CLONE_PARENT = REPO_ROOT / "data" / "dev" / "ir_document"
EVAL_PARENT = REPO_ROOT / "experiments" / "eval"


def _new_run_dir(parent: Path, before: set[Path]) -> Path:
    """Return the single new dir under ``parent`` that wasn't in ``before``.

    Raises ``RuntimeError`` if zero or >1 new dirs appeared — an unambiguous
    signal that the eval invocation didn't behave as expected.
    """
    after = {p for p in parent.iterdir() if p.is_dir()}
    new = after - before
    if len(new) != 1:
        raise RuntimeError(f"expected exactly one new dir under {parent}, got {sorted(new)}")
    return next(iter(new))


def _run(cmd: list[str]) -> None:
    """Run a CLI command, streaming output. Raises on non-zero exit."""
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def _write_derived_config(
    *, dest: Path, pipeline_name: str, clone_root: Path, collection_name: str
) -> Path:
    cfg = derive_config(
        base_config_path=BASE_CONFIG,
        pipeline_name=pipeline_name,
        artifact_dir=clone_root,
        raw_dir=clone_root / "raw",
        qdrant_path=clone_root / "qdrant_db",
        collection_name=collection_name,
    )
    dest.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return dest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-eval",
        action="store_true",
        help="Pass --full-eval to rag-cli eval run (RAGAS judge metrics).",
    )
    args = parser.parse_args(argv)
    full_eval_flag = ["--full-eval"] if args.full_eval else []

    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    clone = CLONE_PARENT / f"_verify-refresh-{ts}"
    raw_dir = clone / "raw"
    raw_dir.mkdir(parents=True)

    # Step 1: clone raw .docx files.
    for src in sorted(RAW_SOURCE_DIR.glob("*.docx")):
        shutil.copy2(src, raw_dir / src.name)
    print(f"cloned {len(list(raw_dir.iterdir()))} raw doc(s) → {raw_dir}")

    # Step 2: write derived config.
    config_a = clone / "config_eval_a.yml"
    config_b = clone / "config_eval_b.yml"
    collection = f"ir_document_mvp3_verify_refresh_{ts.replace('-', '_')}"
    _write_derived_config(
        dest=config_a,
        pipeline_name="rag-ir-mvp3-all-docs-verify-refresh-a",
        clone_root=clone,
        collection_name=collection,
    )
    _write_derived_config(
        dest=config_b,
        pipeline_name="rag-ir-mvp3-all-docs-verify-refresh-b",
        clone_root=clone,
        collection_name=collection,
    )

    # Step 3: full ingest (parse → chunk → enrich → index).
    # Snapshot dirs before so find_ingest_run_dir can filter to the new
    # pipeline run-dir (ignoring ancillary dirs like qdrant_db/).
    before_ingest = {p for p in clone.iterdir() if p.is_dir()}
    _run(["uv", "run", "python", "-m", "xrag.cli", "ingest", "--config", str(config_a)])
    ingest_run_dir = find_ingest_run_dir(clone, before_ingest)
    chunks_path = ingest_run_dir / "chunked" / "chunks.json"
    print(f"ingest produced run dir: {ingest_run_dir.relative_to(REPO_ROOT)}")

    # Step 4: regenerate testset from freshly written chunks using the LLM
    # generator for balanced question-type distribution (50 Qs: direct_lookup,
    # semantic_paraphrase, table_lookup, multi_hop, no_answer).
    fresh_testset_dir = ingest_run_dir / "eval"
    _run(
        [
            "uv",
            "run",
            "python",
            "-m",
            "xrag.cli",
            "eval",
            "create-dataset",
            "--input",
            str(chunks_path),
            "--output-dir",
            str(fresh_testset_dir),
            "--config",
            str(REPO_ROOT / "configs" / "eval-dataset-llm-50.yml"),
        ]
    )
    fresh_testset = fresh_testset_dir / "testset.jsonl"

    # Step 5a: eval against the canonical baseline testset (Eval A).
    EVAL_PARENT.mkdir(parents=True, exist_ok=True)
    before_a = {p for p in EVAL_PARENT.iterdir() if p.is_dir()}
    _run(
        [
            "uv",
            "run",
            "python",
            "-m",
            "xrag.cli",
            "eval",
            "run",
            "--dataset",
            "testset",
            "--input",
            str(BASELINE_TESTSET),
            "--config",
            str(config_a),
            *full_eval_flag,
        ]
    )
    eval_a_dir = _new_run_dir(EVAL_PARENT, before_a)

    # Step 5b: eval against the freshly regenerated testset (Eval B).
    # This testset is LLM-generated (eval-dataset-llm-50.yml): 50 questions
    # across direct_lookup / semantic_paraphrase / table_lookup / multi_hop /
    # no_answer.  Retrieval signals (recall_at_10, element_recall) should land
    # near 1.0 on a healthy index; num_match ~0.74 is expected due to unit
    # formatting differences on numeric answers.
    before_b = {p for p in EVAL_PARENT.iterdir() if p.is_dir()}
    _run(
        [
            "uv",
            "run",
            "python",
            "-m",
            "xrag.cli",
            "eval",
            "run",
            "--dataset",
            "testset",
            "--input",
            str(fresh_testset),
            "--config",
            str(config_b),
            *full_eval_flag,
        ]
    )
    eval_b_dir = _new_run_dir(EVAL_PARENT, before_b)

    print("\n=== verify_chunk_schema_refresh: done ===")
    print(f"REFRESH_EVAL_A_DIR={eval_a_dir.relative_to(REPO_ROOT)}")
    print(f"REFRESH_EVAL_B_DIR={eval_b_dir.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
