"""Micro-benchmark for ``xrag.core.retrieval.dedup.dedup_by_family``.

Runs a few realistic scenarios end-to-end and prints mean / p50 / p95 / p99
timings plus throughput. Uses only the standard library so it can be run
without pytest-benchmark or external deps::

    uv run python scripts/bench/dedup.py

Adjust ``ITERATIONS`` at the bottom to trade wall-clock for precision.
"""

from __future__ import annotations

import random
import statistics
import time
from collections.abc import Callable
from typing import Any

from xrag.core.retrieval.dedup import dedup_by_family


def _make_hits(
    *,
    n: int,
    family_ratio: float,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Synthesize ``n`` ranked hits with the expected payload shape.

    Args:
        n: Number of hits to produce.
        family_ratio: Fraction of hits that share a parent with another hit
            in the list (0.0 = all unrelated, 1.0 = every hit in a family).
        seed: RNG seed for reproducibility.

    Returns:
        A synthetic ranked hit list.
    """
    rng = random.Random(seed)
    hits: list[dict[str, Any]] = []
    # Place family roots first so later hits can reference them by rank.
    num_families = max(1, int(n * family_ratio // 2))
    parents = [f"section-{i}" for i in range(num_families)]
    for i in range(n):
        # ~half of "family" hits are children of an earlier parent; the
        # other half are the parents themselves with a child_chunk_ids
        # link down to some sibling.
        if i < num_families:
            hits.append(
                {
                    "chunk_id": parents[i],
                    "child_chunk_ids": [f"child-{i}-{k}" for k in range(3)],
                    "score": rng.random(),
                }
            )
            continue
        if rng.random() < family_ratio:
            parent = rng.choice(parents)
            hits.append(
                {
                    "chunk_id": f"child-{rng.randint(0, 10_000)}-{i}",
                    "parent_chunk_id": parent,
                    "score": rng.random(),
                }
            )
        else:
            hits.append({"chunk_id": f"standalone-{i}", "score": rng.random()})
    return hits


def _time(
    func: Callable[[], None],
    iterations: int,
) -> tuple[float, float, float, float, float]:
    """Time ``func`` ``iterations`` times, returning (mean, p50, p95, p99, total) µs."""
    samples_ns: list[int] = []
    start_wall = time.perf_counter_ns()
    for _ in range(iterations):
        t0 = time.perf_counter_ns()
        func()
        samples_ns.append(time.perf_counter_ns() - t0)
    total_wall_ns = time.perf_counter_ns() - start_wall

    samples_us = [ns / 1000.0 for ns in samples_ns]
    samples_us.sort()
    mean = statistics.fmean(samples_us)
    p50 = samples_us[iterations // 2]
    p95 = samples_us[int(iterations * 0.95)]
    p99 = samples_us[int(iterations * 0.99)]
    total = total_wall_ns / 1000.0
    return mean, p50, p95, p99, total


def _bench_scenario(
    name: str,
    *,
    input_n: int,
    top_k: int,
    family_ratio: float,
    iterations: int,
) -> tuple[str, int, int, float, int, float, float, float, float]:
    """Time dedup_by_family on a single scenario and return a report row."""
    hits = _make_hits(n=input_n, family_ratio=family_ratio, seed=42)
    # Warmup — JIT-nothing but pays import / branch-predictor cost.
    for _ in range(100):
        dedup_by_family(hits, top_k=top_k)

    out_len = len(dedup_by_family(hits, top_k=top_k))
    mean, p50, p95, p99, total = _time(
        lambda: dedup_by_family(hits, top_k=top_k),
        iterations=iterations,
    )
    ops_per_sec = iterations / (total / 1_000_000.0)
    return (
        name,
        input_n,
        top_k,
        family_ratio,
        out_len,
        mean,
        p50,
        p95,
        p99,
        ops_per_sec,
    )


def main(iterations: int = 20_000) -> None:
    """Run the scenarios and print a fixed-width results table."""
    scenarios = [
        # (label, input_n, top_k, family_ratio, iters_scale)
        ("baseline (top_k=10, overfetch 2x)", 20, 10, 0.5, 1.0),
        ("no families", 20, 10, 0.0, 1.0),
        ("heavy families", 20, 10, 0.9, 1.0),
        ("top_k=50", 100, 50, 0.5, 0.25),
        ("top_k=500", 1000, 500, 0.5, 0.05),
        ("stress (top_k=500, all-family)", 1000, 500, 1.0, 0.05),
    ]

    rows = []
    for name, n, top_k, fam, scale in scenarios:
        iters = max(int(iterations * scale), 1_000)
        rows.append(
            _bench_scenario(
                name,
                input_n=n,
                top_k=top_k,
                family_ratio=fam,
                iterations=iters,
            )
        )

    header = (
        f"{'scenario':<36} {'N':>5} {'top_k':>6} {'fam%':>5} {'out':>4} "
        f"{'mean µs':>8} {'p50 µs':>7} {'p95 µs':>7} {'p99 µs':>7} {'ops/s':>11}"
    )
    print(header)
    print("-" * len(header))
    for name, n, top_k, family_ratio, out_len, mean, p50, p95, p99, ops in rows:
        print(
            f"{name:<36} {n:>5} {top_k:>6} {family_ratio * 100:>4.0f}% "
            f"{out_len:>4} {mean:>8.2f} {p50:>7.2f} {p95:>7.2f} {p99:>7.2f} "
            f"{ops:>11,.0f}"
        )


if __name__ == "__main__":
    main()
