from __future__ import annotations

from pathlib import Path

import yaml

from src.config.models import AppConfig, PreprocessConfig


def load_config(path: str | Path) -> AppConfig:
    """Load and validate YAML config into the repo config model.

    Args:
        path: Filesystem path to the YAML config.

    Returns:
        The validated application config.
    """
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text()) or {}
    return AppConfig.model_validate(data)


def load_preprocess_config(path: str | Path) -> PreprocessConfig:
    """Load and validate YAML config into the preprocess config model.

    Args:
        path: Filesystem path to the YAML config.

    Returns:
        The validated preprocess config.
    """
    config_path = Path(path)
    data = yaml.safe_load(config_path.read_text()) or {}
    if isinstance(data, dict) and "preprocess" in data:
        data = data["preprocess"] or {}
    return PreprocessConfig.model_validate(data)
