"""Compare two eval run dirs against per-metric tolerance bands.

Usage:
    compare_eval.py <baseline-run-dir> <candidate-run-dir> \\
        [--tolerance-profile {strict,loose,convert}]

Reads ``eval_results.json`` from each run dir, prints a delta table,
and exits 1 on any HARD-tier regression beyond the tolerance band.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TOLERANCE_PROFILES: dict[str, dict[str, dict[str, float]]] = {
    "strict": {
        "HARD": {
            "deterministic.recall_at_10": 0.01,
            "deterministic.mrr_at_10": 0.02,
            "deterministic.element_recall": 0.01,
            "deterministic.numeric_match": 0.05,
        },
        "WARN": {
            "faithfulness": 0.05,
            "answer_relevancy": 0.07,
            "context_precision": 0.05,
            "deterministic.substring_match": 0.05,
        },
    },
    "loose": {
        "HARD": {},
        "WARN": {
            "deterministic.recall_at_10": 0.05,
            "deterministic.mrr_at_10": 0.05,
            "deterministic.element_recall": 0.05,
            "deterministic.numeric_match": 0.10,
            "deterministic.substring_match": 0.07,
            "faithfulness": 0.07,
            "answer_relevancy": 0.10,
            "context_precision": 0.07,
        },
    },
    "convert": {
        "HARD": {
            "deterministic.recall_at_10": 0.005,
            "deterministic.mrr_at_10": 0.005,
            "deterministic.element_recall": 0.005,
            "deterministic.numeric_match": 0.02,
        },
        "WARN": {
            "faithfulness": 0.05,
            "answer_relevancy": 0.07,
            "context_precision": 0.05,
            "deterministic.substring_match": 0.05,
        },
    },
}


def load_metrics(run_dir: Path) -> dict[str, float]:
    """Return the ``scores`` subtree from ``<run_dir>/eval_results.json``."""
    payload = json.loads((Path(run_dir) / "eval_results.json").read_text())
    return dict(payload["scores"])


def compute_deltas(
    baseline: dict[str, float],
    candidate: dict[str, float],
    *,
    metrics: list[str],
) -> list[dict[str, object]]:
    """Return one row per requested metric: baseline, candidate, delta = candidate − baseline.

    A metric absent from the candidate yields ``candidate=None`` and
    ``delta=None`` so the renderer can mark it as missing rather than
    silently dropping it.
    """
    rows: list[dict[str, object]] = []
    for name in metrics:
        b = baseline.get(name)
        c = candidate.get(name)
        delta = round(c - b, 6) if (b is not None and c is not None) else None
        rows.append({"name": name, "baseline": b, "candidate": c, "delta": delta})
    return rows


def apply_tolerance_profile(
    deltas: list[dict[str, object]], *, profile: str
) -> list[dict[str, object]]:
    """Tag each delta row with ``tier`` and ``status`` per the named tolerance profile.

    Status values:
        PASS         within tolerance band, or improvement (regression-only fails)
        REGRESSION   HARD-tier metric below baseline by more than the band
        IMPROVEMENT  HARD-tier metric above baseline by more than the band
        DRIFT        WARN-tier metric outside the band in either direction
        MISSING      candidate did not report this metric
        UNTRACKED    metric is not in the profile at all
    """
    profile_def = TOLERANCE_PROFILES[profile]
    hard = profile_def["HARD"]
    warn = profile_def["WARN"]
    tagged: list[dict[str, object]] = []
    for row in deltas:
        name = row["name"]
        delta = row["delta"]
        if name in hard:
            tier = "HARD"
            band = hard[name]
        elif name in warn:
            tier = "WARN"
            band = warn[name]
        else:
            tagged.append({**row, "tier": "UNTRACKED", "status": "UNTRACKED", "band": None})
            continue
        if delta is None:
            status = "MISSING"
        elif abs(delta) <= band:
            status = "PASS"
        elif tier == "HARD":
            status = "REGRESSION" if delta < 0 else "IMPROVEMENT"
        else:
            status = "DRIFT"
        tagged.append({**row, "tier": tier, "status": status, "band": band})
    return tagged


def render_table(verdicts: list[dict[str, object]]) -> str:
    """Render a markdown table summarising verdicts (one row per metric)."""
    header = "| Metric | Baseline | Candidate | Delta | Tier | Band | Status |"
    sep = "|---|---|---|---|---|---|---|"
    lines = [header, sep]
    for v in verdicts:
        baseline = v["baseline"]
        candidate = v["candidate"]
        delta = v["delta"]
        band = v.get("band")
        baseline_s = f"{baseline:.4f}" if isinstance(baseline, float) else "—"
        candidate_s = f"{candidate:.4f}" if isinstance(candidate, float) else "—"
        delta_s = f"{delta:+.4f}" if isinstance(delta, float) else "—"
        band_s = f"±{band:.3f}" if isinstance(band, float) else "—"
        lines.append(
            f"| {v['name']} | {baseline_s} | {candidate_s} | {delta_s} | "
            f"{v['tier']} | {band_s} | {v['status']} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: compare two eval run dirs, write report, return exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Run dir holding baseline eval_results.json.")
    parser.add_argument("candidate", type=Path, help="Run dir holding candidate eval_results.json.")
    parser.add_argument(
        "--tolerance-profile",
        choices=sorted(TOLERANCE_PROFILES),
        default="strict",
    )
    args = parser.parse_args(argv)

    baseline_metrics = load_metrics(args.baseline)
    candidate_metrics = load_metrics(args.candidate)
    profile = TOLERANCE_PROFILES[args.tolerance_profile]
    tracked = sorted({*profile["HARD"], *profile["WARN"]})
    deltas = compute_deltas(baseline_metrics, candidate_metrics, metrics=tracked)
    verdicts = apply_tolerance_profile(deltas, profile=args.tolerance_profile)

    table = render_table(verdicts)
    header = (
        f"# Compare report\n\n"
        f"- Baseline: `{args.baseline}`\n"
        f"- Candidate: `{args.candidate}`\n"
        f"- Tolerance profile: `{args.tolerance_profile}`\n\n"
    )
    report = header + table + "\n"
    print(report)
    (args.candidate / "compare_report.md").write_text(report)

    has_regression = any(v["status"] == "REGRESSION" for v in verdicts)
    return 1 if has_regression else 0


if __name__ == "__main__":
    sys.exit(main())
