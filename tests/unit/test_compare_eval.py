from __future__ import annotations

import json
from pathlib import Path

from scripts.eval.compare_eval import (
    apply_tolerance_profile,
    compute_deltas,
    load_metrics,
    main,
    render_table,
)


def _write_eval_results(path: Path, scores: dict[str, float]) -> None:
    path.write_text(json.dumps({"timestamp": "x", "scores": scores}))


def test_load_metrics_returns_scores_dict(tmp_path: Path) -> None:
    """load_metrics reads eval_results.json and returns the scores subtree."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_eval_results(
        run_dir / "eval_results.json",
        {"deterministic.recall_at_10": 0.987, "faithfulness": 0.876},
    )

    metrics = load_metrics(run_dir)

    assert metrics["deterministic.recall_at_10"] == 0.987
    assert metrics["faithfulness"] == 0.876


def test_compute_deltas_subtracts_baseline_from_candidate() -> None:
    """compute_deltas yields one row per requested metric with delta = candidate - baseline."""
    baseline = {"deterministic.recall_at_10": 0.987, "faithfulness": 0.876}
    candidate = {"deterministic.recall_at_10": 0.985, "faithfulness": 0.890}

    deltas = compute_deltas(
        baseline,
        candidate,
        metrics=["deterministic.recall_at_10", "faithfulness"],
    )

    assert deltas == [
        {
            "name": "deterministic.recall_at_10",
            "baseline": 0.987,
            "candidate": 0.985,
            "delta": -0.002,
        },
        {
            "name": "faithfulness",
            "baseline": 0.876,
            "candidate": 0.890,
            "delta": 0.014,
        },
    ]


def test_compute_deltas_handles_missing_metric_in_candidate() -> None:
    """When a metric is missing from candidate, candidate is None and delta is None."""
    baseline = {"deterministic.recall_at_10": 0.987}
    candidate: dict[str, float] = {}

    deltas = compute_deltas(baseline, candidate, metrics=["deterministic.recall_at_10"])

    assert deltas == [
        {
            "name": "deterministic.recall_at_10",
            "baseline": 0.987,
            "candidate": None,
            "delta": None,
        }
    ]


def test_strict_profile_hard_metric_within_band_passes() -> None:
    """A HARD-tier metric within tolerance is verdict=PASS."""
    delta_row = {
        "name": "deterministic.recall_at_10",
        "baseline": 0.987,
        "candidate": 0.985,
        "delta": -0.002,
    }

    verdicts = apply_tolerance_profile([delta_row], profile="strict")

    assert verdicts[0]["tier"] == "HARD"
    assert verdicts[0]["status"] == "PASS"


def test_strict_profile_hard_metric_below_band_is_regression() -> None:
    """A HARD-tier metric falling more than band below baseline is REGRESSION."""
    delta_row = {
        "name": "deterministic.recall_at_10",
        "baseline": 0.987,
        "candidate": 0.950,
        "delta": -0.037,
    }

    verdicts = apply_tolerance_profile([delta_row], profile="strict")

    assert verdicts[0]["tier"] == "HARD"
    assert verdicts[0]["status"] == "REGRESSION"


def test_hard_improvement_above_band_is_flagged_not_failed() -> None:
    """A HARD-tier metric exceeding baseline by more than band is IMPROVEMENT (advisory)."""
    delta_row = {
        "name": "deterministic.recall_at_10",
        "baseline": 0.500,
        "candidate": 0.600,
        "delta": 0.100,
    }

    verdicts = apply_tolerance_profile([delta_row], profile="strict")

    assert verdicts[0]["tier"] == "HARD"
    assert verdicts[0]["status"] == "IMPROVEMENT"


def test_warn_metric_outside_band_is_drift_in_either_direction() -> None:
    """A WARN-tier metric outside its band is DRIFT regardless of direction."""
    rows = [
        {"name": "faithfulness", "baseline": 0.876, "candidate": 0.950, "delta": 0.074},
        {"name": "context_precision", "baseline": 0.860, "candidate": 0.700, "delta": -0.160},
    ]

    verdicts = apply_tolerance_profile(rows, profile="strict")

    assert all(v["tier"] == "WARN" for v in verdicts)
    assert [v["status"] for v in verdicts] == ["DRIFT", "DRIFT"]


def test_untracked_metric_passes_through_with_untracked_status() -> None:
    """A metric not listed in the profile is tagged UNTRACKED, neither passing nor failing."""
    delta_row = {
        "name": "latency.retrieval_ms.p95",
        "baseline": 607.0,
        "candidate": 800.0,
        "delta": 193.0,
    }

    verdicts = apply_tolerance_profile([delta_row], profile="strict")

    assert verdicts[0]["tier"] == "UNTRACKED"
    assert verdicts[0]["status"] == "UNTRACKED"


def test_missing_candidate_metric_is_status_missing() -> None:
    """When candidate dropped a tracked metric, status is MISSING for visibility."""
    delta_row = {
        "name": "faithfulness",
        "baseline": 0.876,
        "candidate": None,
        "delta": None,
    }

    verdicts = apply_tolerance_profile([delta_row], profile="strict")

    assert verdicts[0]["status"] == "MISSING"


def test_convert_profile_is_tighter_than_strict() -> None:
    """Convert mode rejects a 0.01 retrieval drop that strict mode tolerates."""
    delta_row = {
        "name": "deterministic.recall_at_10",
        "baseline": 0.987,
        "candidate": 0.977,
        "delta": -0.010,
    }

    strict = apply_tolerance_profile([delta_row], profile="strict")
    convert = apply_tolerance_profile([delta_row], profile="convert")

    assert strict[0]["status"] == "PASS"
    assert convert[0]["status"] == "REGRESSION"


def _make_run(path: Path, scores: dict[str, float]) -> Path:
    path.mkdir(parents=True)
    _write_eval_results(path / "eval_results.json", scores)
    return path


def test_main_exits_zero_when_all_hard_metrics_pass(tmp_path: Path) -> None:
    """No HARD regressions → exit 0; compare_report.md is written under candidate dir."""
    baseline = _make_run(
        tmp_path / "baseline",
        {
            "deterministic.recall_at_10": 0.987,
            "deterministic.mrr_at_10": 0.753,
            "deterministic.element_recall": 0.996,
            "deterministic.numeric_match": 0.786,
        },
    )
    candidate = _make_run(
        tmp_path / "candidate",
        {
            "deterministic.recall_at_10": 0.985,
            "deterministic.mrr_at_10": 0.748,
            "deterministic.element_recall": 0.994,
            "deterministic.numeric_match": 0.770,
        },
    )

    rc = main([str(baseline), str(candidate), "--tolerance-profile", "strict"])

    assert rc == 0
    report = (candidate / "compare_report.md").read_text()
    assert "deterministic.recall_at_10" in report
    assert "PASS" in report


def test_main_exits_one_on_hard_regression(tmp_path: Path) -> None:
    """A HARD-tier metric falling beyond its band → exit 1, report still written."""
    baseline = _make_run(tmp_path / "b", {"deterministic.recall_at_10": 0.987})
    candidate = _make_run(tmp_path / "c", {"deterministic.recall_at_10": 0.500})

    rc = main([str(baseline), str(candidate), "--tolerance-profile", "strict"])

    assert rc == 1
    assert "REGRESSION" in (candidate / "compare_report.md").read_text()


def test_render_table_contains_metric_delta_and_status() -> None:
    """render_table produces a markdown block listing each row with its verdict."""
    verdicts = [
        {
            "name": "deterministic.recall_at_10",
            "baseline": 0.987,
            "candidate": 0.985,
            "delta": -0.002,
            "tier": "HARD",
            "band": 0.01,
            "status": "PASS",
        },
        {
            "name": "faithfulness",
            "baseline": 0.876,
            "candidate": 0.700,
            "delta": -0.176,
            "tier": "WARN",
            "band": 0.05,
            "status": "DRIFT",
        },
    ]

    table = render_table(verdicts)

    assert "deterministic.recall_at_10" in table
    assert "0.987" in table and "0.985" in table
    assert "-0.002" in table
    assert "PASS" in table
    assert "faithfulness" in table
    assert "DRIFT" in table
    # Markdown table separator row present.
    assert "|---" in table or "| ---" in table
