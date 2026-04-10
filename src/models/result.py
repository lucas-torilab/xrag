from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ParsedSourceMetadata(BaseModel):
    """Per-source metadata captured during parsing."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str
    source_path: str
    provider: str
    job_id: str
    status: str


class ParseBundle(BaseModel):
    """Aggregate raw parser output before artifact persistence."""

    model_config = ConfigDict(extra="forbid")

    raw_outputs: dict[str, Any] = Field(default_factory=dict)
    source_metadata: list[ParsedSourceMetadata] = Field(default_factory=list)


class PipelineResult(BaseModel):
    """Structured result returned by the CLI pipeline."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    output_dir: str
    manifest_path: str
    raw_outputs_path: str
    telemetry_path: str


class ReviewResult(BaseModel):
    """Structured result returned by the parser review pipeline."""

    model_config = ConfigDict(extra="forbid")

    input_path: str
    output_path: str
    output_format: str


class PreprocessWarning(BaseModel):
    """Structured warning emitted by parser preprocessing."""

    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    count: int | None = None
    element_ids: list[str] = Field(default_factory=list)


class PreprocessResult(BaseModel):
    """Structured result returned by parser preprocessing."""

    model_config = ConfigDict(extra="forbid")

    input_path: str
    output_dir: str
    normalized_elements_path: str
    review_html_path: str
    warning_count: int
    warnings: list[PreprocessWarning] = Field(default_factory=list)
