"""Read experiments/eval/experiments.jsonl and print Markdown rows.

Usage:
    uv run python scripts/eval/compile_benchmark.py [--filter <config-stem-prefix>]

Emits one row per run in the same column layout as docs/BENCHMARK.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--filter", default="", help="Only include runs whose config stem starts with this prefix."
    )
    parser.add_argument(
        "--log",
        default="experiments/eval/experiments.jsonl",
        help="Path to the experiments log.",
    )
    args = parser.parse_args()

    log_path = Path(args.log)
    if not log_path.exists():
        print(f"No experiments log at {log_path}")
        return

    rows: list[dict] = []
    with log_path.open() as f:
        for line in f:
            entry = json.loads(line)
            cfg = entry.get("config", {})
            pipeline_name = cfg.get("pipeline", "?")
            if args.filter and not pipeline_name.startswith(args.filter):
                continue
            rows.append(entry)

    if not rows:
        print("No matching runs.")
        return

    # Header
    print("| # | Config | Chunker | Retriever | top_k | LLM | Recall@10 | "
          "fa | ar | cp | ret_p95 | e2e_p95 | Artifacts |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    def fmt(scores: dict, key: str, prec: int = 2) -> str:
        v = scores.get(key)
        return f"{v:.{prec}f}" if v is not None else "—"

    def fmt_ms(scores: dict, key: str) -> str:
        v = scores.get(key)
        return f"{v:.0f}ms" if v is not None else "—"

    for i, entry in enumerate(rows, 1):
        cfg = entry.get("config", {})
        scores = entry.get("scores", {})
        ret_opts = cfg.get("retrieval_options", {}) or {}
        gen_opts = cfg.get("generation_options", {}) or {}

        top_k = ret_opts.get("top_k", "?")
        model = gen_opts.get("model", "?")

        artifacts_dir = entry.get("artifacts", {}).get("eval_results", "")
        art_name = Path(artifacts_dir).parent.name if artifacts_dir else "—"

        print(
            f"| {i:02d} | {cfg.get('pipeline', '?')} | "
            f"{cfg.get('chunker', '?')} | "
            f"{cfg.get('retrieval', '?')} | "
            f"{top_k} | {model} | "
            f"{fmt(scores, 'deterministic.retrieval_recall', 3)} | "
            f"{fmt(scores, 'faithfulness', 2)} | "
            f"{fmt(scores, 'answer_relevancy', 2)} | "
            f"{fmt(scores, 'context_precision', 2)} | "
            f"{fmt_ms(scores, 'latency.retrieval_ms.p95')} | "
            f"{fmt_ms(scores, 'latency.e2e_ms.p95')} | "
            f"[{art_name}](../experiments/eval/{art_name}/) |"
        )


if __name__ == "__main__":
    main()
