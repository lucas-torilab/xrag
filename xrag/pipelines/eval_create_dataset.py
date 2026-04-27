from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

from xrag.config.models import DatasetGenerationConfig, ProviderConfig
from xrag.core.dataset_generation.factory import build_dataset_generator
from xrag.models.result import EvalCreateDatasetResult
from xrag.pipelines.helpers import flatten_chunks


def _log(msg: str) -> None:
    """Print progress to stderr so stdout stays machine-parseable."""
    print(msg, file=sys.stderr, flush=True)


def run_eval_create_dataset_pipeline(
    input_path: Path,
    output_dir: Path | None = None,
    config: DatasetGenerationConfig | None = None,
) -> EvalCreateDatasetResult:
    """Generate evaluation QA dataset from chunk artifacts.

    Args:
        input_path: Path to chunks.json from a chunk prepare run.
        output_dir: Optional explicit output directory for eval artifacts.
        config: Optional dataset generation config.

    Returns:
        Structured eval dataset generation result.
    """
    t0 = time.time()

    payload = json.loads(input_path.read_text())
    chunks = flatten_chunks(payload)
    resolved_output_dir = _resolve_output_dir(input_path=input_path, output_dir=output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    gen_config = config or DatasetGenerationConfig(
        dataset_generation=ProviderConfig(provider="template", options={})
    )
    provider = gen_config.dataset_generation.provider

    # Chunk summary
    type_counts = Counter(c.get("chunk_type", "?") for c in chunks)
    _log(f"Input:    {input_path}")
    _log(f"Chunks:   {len(chunks)} ({', '.join(f'{v} {k}' for k, v in type_counts.items())})")
    _log(f"Provider: {provider}")
    if provider == "llm":
        dist = gen_config.dataset_generation.options.get("distribution", {})
        if dist:
            _log(f"Target:   {sum(dist.values())} questions ({dist})")
    _log("")

    generator = build_dataset_generator(gen_config.dataset_generation, llm_config=gen_config.llm)

    _log("Generating questions...")
    t_gen = time.time()
    examples = generator.run(chunks=chunks, options=gen_config.dataset_generation.options)
    gen_elapsed = time.time() - t_gen
    _log(f"Generated {len(examples)} questions in {gen_elapsed:.1f}s")
    _log("")

    # Write output
    dataset_path = resolved_output_dir / "testset.jsonl"
    with dataset_path.open("w") as fh:
        for example in examples:
            fh.write(json.dumps(example) + "\n")

    # Compute stats
    table_chunks_processed = sum(
        1 for c in chunks if c.get("chunk_type") == "table" and c.get("table_html")
    )
    category_counts = dict(
        Counter(
            ex.get("metadata", {}).get("category", ex.get("reasoning_type", "?")) for ex in examples
        )
    )
    difficulty_counts = dict(Counter(ex.get("difficulty", "?") for ex in examples))
    validation_counts = dict(
        Counter(ex.get("metadata", {}).get("validation_status", "?") for ex in examples)
    )

    elapsed = time.time() - t0

    # Print summary
    _log("=== Results ===")
    _log(f"Total:      {len(examples)} questions")
    _log(f"Categories: {category_counts}")
    _log(f"Difficulty: {difficulty_counts}")
    _log(f"Validation: {validation_counts}")
    _log(f"Output:     {dataset_path}")
    _log(f"Time:       {elapsed:.1f}s")

    return EvalCreateDatasetResult(
        input_path=str(input_path),
        output_dir=str(resolved_output_dir),
        dataset_path=str(dataset_path),
        example_count=len(examples),
        table_chunks_processed=table_chunks_processed,
        generator_provider=provider,
        total_chunks=len(chunks),
        elapsed_seconds=round(elapsed, 1),
        category_counts=category_counts,
        difficulty_counts=difficulty_counts,
        validation_counts=validation_counts,
    )


def _resolve_output_dir(input_path: Path, output_dir: Path | None) -> Path:
    """Resolve the output directory for eval dataset artifacts."""
    if output_dir is not None:
        return output_dir
    return input_path.parent.parent / "eval"
