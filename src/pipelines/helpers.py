from __future__ import annotations

from pathlib import Path

from src.config.models import AppConfig
from src.core.common.ids import new_run_id


def resolve_output_dir(config: AppConfig, output_dir: Path | None) -> tuple[str, Path]:
    """Resolve the artifact output directory for a run.

    Args:
        config: Application config.
        output_dir: Optional explicit output directory override.

    Returns:
        Tuple of run id and resolved output directory path.
    """
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        run_id = output_dir.name
        return run_id, output_dir

    run_id = new_run_id(prefix=config.pipeline.name)
    resolved = config.pipeline.artifact_dir / run_id
    resolved.mkdir(parents=True, exist_ok=True)
    return run_id, resolved
