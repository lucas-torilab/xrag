from __future__ import annotations

import json
from pathlib import Path

from src.config.models import DatasetGenerationConfig, ProviderConfig
from src.core.dataset_generation.factory import build_dataset_generator
from src.models.result import EvalCreateDatasetResult
from src.pipelines.helpers import flatten_chunks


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
    payload = json.loads(input_path.read_text())
    chunks = flatten_chunks(payload)
    resolved_output_dir = _resolve_output_dir(input_path=input_path, output_dir=output_dir)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    gen_config = config or DatasetGenerationConfig(
        dataset_generation=ProviderConfig(provider="template", options={})
    )
    generator = build_dataset_generator(gen_config.dataset_generation)
    examples = generator.run(chunks=chunks, options=gen_config.dataset_generation.options)

    dataset_path = resolved_output_dir / "testset.jsonl"
    with dataset_path.open("w") as fh:
        for example in examples:
            fh.write(json.dumps(example) + "\n")

    table_chunks_processed = sum(
        1 for c in chunks if c.get("chunk_type") == "table" and c.get("table_html")
    )

    return EvalCreateDatasetResult(
        input_path=str(input_path),
        output_dir=str(resolved_output_dir),
        dataset_path=str(dataset_path),
        example_count=len(examples),
        table_chunks_processed=table_chunks_processed,
        generator_provider=gen_config.dataset_generation.provider,
    )



def _resolve_output_dir(input_path: Path, output_dir: Path | None) -> Path:
    """Resolve the output directory for eval dataset artifacts."""
    if output_dir is not None:
        return output_dir
    return input_path.parent.parent / "eval"
