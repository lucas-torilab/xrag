from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class PipelineConfig(BaseModel):
    """Top-level pipeline execution settings."""

    model_config = ConfigDict(extra="forbid")

    name: str = "default"
    mode: Literal["parser_only", "full"] = "parser_only"
    artifact_dir: Path = Path("data/artifacts")


class SourceConfig(BaseModel):
    """One input source document declaration."""

    model_config = ConfigDict(extra="forbid")

    path: Path
    doc_id: str


class ProviderConfig(BaseModel):
    """Provider selection and provider-specific options."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    options: dict[str, Any] = Field(default_factory=dict)


class AppConfig(BaseModel):
    """Full runtime application configuration."""

    model_config = ConfigDict(extra="forbid")

    pipeline: PipelineConfig
    sources: list[SourceConfig]
    parser: ProviderConfig
    artifact_store: ProviderConfig = Field(
        default_factory=lambda: ProviderConfig(provider="local_fs", options={})
    )
    indexing: dict[str, Any] | None = None
