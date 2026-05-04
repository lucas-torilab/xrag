"""Convert-mode verification: migrate baseline legacy artifacts, re-index, eval.

Pipeline:

    1. Clone the canonical baseline run dir into _verify-convert-<TS>/.
    2. Snapshot the chunk-id set from the cloned legacy chunks.json.
    3. Run scripts/eval/migrate_chunk_artifacts.py on the cloned chunks.json.
    4. Re-snapshot the post-migration chunk-id set; assert bijection
       (the IDENTITY-SET GUARDRAIL — exits 1 on any drop, addition, or change).
    5. Write a derived config that points qdrant + collection at the clone.
    6. Run ``rag-cli indexing`` from the migrated artifact.
    7. Run ``rag-cli eval run`` against the cloned baseline testset.

Stdout ends with::

    CONVERT_RUN_DIR=experiments/eval/<...-verify-convert-...>
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

from scripts.eval.verify_chunk_schema_lib import (
    chunk_id_set_from_artifact,
    derive_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
BASE_CONFIG = REPO_ROOT / "configs" / "rag-ir-mvp3-all-docs.yml"
BASELINE_RUN_DIR = REPO_ROOT / "data/dev/ir_document/rag-ir-mvp3-all-docs_20260426T155109Z_0c6211a1"
CLONE_PARENT = REPO_ROOT / "data" / "dev" / "ir_document"
EVAL_PARENT = REPO_ROOT / "experiments" / "eval"
MIGRATE_SCRIPT = REPO_ROOT / "scripts" / "eval" / "migrate_chunk_artifacts.py"


def _run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=REPO_ROOT)


def _new_run_dir(parent: Path, before: set[Path]) -> Path:
    after = {p for p in parent.iterdir() if p.is_dir()}
    new = after - before
    if len(new) != 1:
        raise RuntimeError(f"expected exactly one new dir under {parent}, got {sorted(new)}")
    return next(iter(new))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-eval",
        action="store_true",
        help="Pass --full-eval to rag-cli eval run (RAGAS judge metrics).",
    )
    args = parser.parse_args(argv)
    full_eval_flag = ["--full-eval"] if args.full_eval else []

    if not BASELINE_RUN_DIR.is_dir():
        print(f"baseline run dir not found: {BASELINE_RUN_DIR}", file=sys.stderr)
        return 1

    ts = datetime.now(UTC).strftime("%Y%m%d-%H%M")
    clone = CLONE_PARENT / f"_verify-convert-{ts}"

    # Step 1: clone baseline run dir.
    print(f"cloning {BASELINE_RUN_DIR} → {clone}")
    shutil.copytree(BASELINE_RUN_DIR, clone)

    chunks_path = clone / "chunked" / "chunks.json"
    if not chunks_path.exists():
        print(f"chunks.json missing under clone: {chunks_path}", file=sys.stderr)
        return 1

    # Step 2: pre-migration chunk-id set.
    pre_ids = chunk_id_set_from_artifact(chunks_path)
    print(f"pre-migration chunk count: {len(pre_ids)}")

    # Step 3: migrate.
    _run(["uv", "run", "python", str(MIGRATE_SCRIPT), str(chunks_path)])

    # Step 4: identity-set guardrail.
    post_ids = chunk_id_set_from_artifact(chunks_path)
    print(f"post-migration chunk count: {len(post_ids)}")
    if pre_ids != post_ids:
        added = post_ids - pre_ids
        removed = pre_ids - post_ids
        print("IDENTITY-SET GUARDRAIL FAILED:", file=sys.stderr)
        if added:
            print(f"  added IDs ({len(added)}): {sorted(added)[:5]}...", file=sys.stderr)
        if removed:
            print(f"  removed IDs ({len(removed)}): {sorted(removed)[:5]}...", file=sys.stderr)
        return 1
    print("identity-set guardrail PASS — pre/post chunk IDs are bijective")

    # Step 5: derived config.
    config_path = clone / "config_convert.yml"
    collection = f"ir_document_mvp3_verify_convert_{ts.replace('-', '_')}"
    cfg = derive_config(
        base_config_path=BASE_CONFIG,
        pipeline_name="rag-ir-mvp3-all-docs-verify-convert",
        artifact_dir=clone,
        raw_dir=clone / "raw",
        qdrant_path=clone / "qdrant_db",
        collection_name=collection,
    )
    config_path.write_text(yaml.safe_dump(cfg, sort_keys=False))

    # Step 6: re-index from converted chunks.
    _run(
        [
            "uv",
            "run",
            "python",
            "-m",
            "xrag.cli",
            "indexing",
            "--input",
            str(chunks_path),
            "--config",
            str(config_path),
        ]
    )

    # Step 7: eval against the cloned baseline testset.
    EVAL_PARENT.mkdir(parents=True, exist_ok=True)
    before = {p for p in EVAL_PARENT.iterdir() if p.is_dir()}
    cloned_testset = clone / "eval" / "testset.jsonl"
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
            str(cloned_testset),
            "--config",
            str(config_path),
            *full_eval_flag,
        ]
    )
    convert_dir = _new_run_dir(EVAL_PARENT, before)

    print("\n=== verify_chunk_schema_convert: done ===")
    print(f"CONVERT_RUN_DIR={convert_dir.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
