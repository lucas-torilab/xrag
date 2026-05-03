from __future__ import annotations

from pathlib import Path

import pytest

from xrag.config.loader import load_chunker_config, load_config, load_preprocess_config
from xrag.config.settings import Settings
from xrag.config.validator import validate_config


def test_load_config_parses_baseline_config() -> None:
    """Load the baseline config into the Pydantic config model."""
    config = load_config("configs/baseline.yml")

    assert config.pipeline.name == "baseline"
    assert config.pipeline.mode == "parser_only"
    assert config.parser.provider == "unstructured"
    assert config.sources[0].doc_id == "avatar_comments_doc"
    assert config.preprocess.steps.merge_table_columns is False
    assert config.chunker.provider == "section_table"
    assert config.enrichment.pipeline == []


def test_load_config_parses_enrichment_config(tmp_path: Path) -> None:
    """Load app config with enrichment settings."""
    config_path = tmp_path / "rag.yml"
    config_path.write_text(
        """
pipeline:
  name: rag
  mode: full
  artifact_dir: data/artifacts
sources:
  - path: data/raw/example.pdf
    doc_id: example
parser:
  provider: unstructured
  options: {}
enrichment:
  pipeline:
    - table_context
    - auto_keywords
  options:
    table_context:
      table_context_size: 64
    auto_keywords:
      topn: 5
embedding:
  provider: openai
  options: {}
vector_store:
  provider: chroma
  options: {}
""".strip()
    )

    config = load_config(config_path)

    assert config.enrichment.pipeline == ["table_context", "auto_keywords"]
    assert config.enrichment.options["table_context"]["table_context_size"] == 64
    assert config.enrichment.options["auto_keywords"]["topn"] == 5


def test_load_preprocess_config_supports_standalone_yaml(tmp_path: Path) -> None:
    """Load a standalone preprocess config file."""
    config_path = tmp_path / "preprocess.yml"
    config_path.write_text(
        """
steps:
  merge_table_columns: true
  normalize_unicode: false
""".strip()
    )

    config = load_preprocess_config(config_path)

    assert config.steps.merge_table_columns is True
    assert config.steps.normalize_unicode is False


def test_load_chunker_config_supports_standalone_yaml(tmp_path: Path) -> None:
    """Load a standalone chunker config file."""
    config_path = tmp_path / "chunker.yml"
    config_path.write_text(
        """
provider: ragflow
options:
  chunk_token_size: 128
  use_parent_child: true
""".strip()
    )

    config = load_chunker_config(config_path)

    assert config.provider == "ragflow"
    assert config.options["chunk_token_size"] == 128
    assert config.options["use_parent_child"] is True


def test_validate_parser_config_pure_rejects_missing_unstructured_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The parser validator emits its UNSTRUCTURED_API_KEY error purely from
    its arguments — no monkey-patching of ``get_settings``.

    Asserts the validator-purity contract from issue #19 (story #16): the
    error semantics are the same as before, but they must come from the
    explicitly-supplied ``settings`` instance, not a process global.
    """
    monkeypatch.setattr(Path, "exists", lambda self: True)
    config = load_config("configs/baseline.yml")

    with pytest.raises(ValueError, match="UNSTRUCTURED_API_KEY is required"):
        validate_config(config, command="parser", settings=Settings(unstructured_api_key=None))


def test_validate_config_requires_unstructured_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail validation when Unstructured is configured without an API key."""
    monkeypatch.setattr(Path, "exists", lambda self: True)
    config = load_config("configs/baseline.yml")

    with pytest.raises(ValueError, match="UNSTRUCTURED_API_KEY is required"):
        validate_config(config, command="parser", settings=Settings(unstructured_api_key=None))


def test_validate_config_accepts_unstructured_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pass validation when the Unstructured API key is present."""
    monkeypatch.setattr(Path, "exists", lambda self: True)
    config = load_config("configs/baseline.yml")

    validate_config(config, command="parser", settings=Settings(unstructured_api_key="test-key"))


def test_validate_config_rejects_missing_source(tmp_path: Path) -> None:
    """Fail validation when a configured source file does not exist."""
    config_path = tmp_path / "missing-source.yml"
    config_path.write_text(
        """
pipeline:
  name: test
  mode: parser_only
  artifact_dir: data/artifacts
sources:
  - path: missing.docx
    doc_id: missing
parser:
  provider: unstructured
  options: {}
artifact_store:
  provider: local_fs
  options: {}
""".strip()
    )

    config = load_config(config_path)

    with pytest.raises(FileNotFoundError, match="source file not found"):
        validate_config(
            config, command="parser", settings=Settings(unstructured_api_key="test-key")
        )


# --- P0 #3: registry-based validators for query/eval ---


def _build_rag_config_yaml(tmp_path: Path, *, omit: str | None = None) -> Path:
    """Write a minimal RAG-shaped YAML config; optionally omit one section."""
    sections = {
        "embedding": "embedding:\n  provider: openai\n  options: {}",
        "vector_store": "vector_store:\n  provider: chroma\n  options: {}",
        "retrieval": "retrieval:\n  provider: simple\n  options:\n    top_k: 3",
        "generation": "generation:\n  provider: openai\n  options: {}",
    }
    if omit is not None:
        sections.pop(omit)

    base = """
pipeline:
  name: test
  mode: full
  artifact_dir: data/artifacts
sources:
  - path: dummy.pdf
    doc_id: test
parser:
  provider: unstructured
  options: {}
""".strip()
    body = base + "\n" + "\n".join(sections.values()) + "\n"
    path = tmp_path / "rag.yml"
    path.write_text(body)
    return path


def test_validate_config_query_requires_embedding(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``validate_config(config, "query")`` rejects a config missing embedding."""
    monkeypatch.setattr(Path, "exists", lambda self: True)
    config_path = _build_rag_config_yaml(tmp_path, omit="embedding")
    config = load_config(config_path)
    with pytest.raises(ValueError, match="embedding"):
        validate_config(config, command="query", settings=Settings())


def test_validate_config_query_requires_vector_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``validate_config(config, "query")`` rejects a config missing vector_store."""
    monkeypatch.setattr(Path, "exists", lambda self: True)
    config_path = _build_rag_config_yaml(tmp_path, omit="vector_store")
    config = load_config(config_path)
    with pytest.raises(ValueError, match="vector_store"):
        validate_config(config, command="query", settings=Settings())


def test_validate_config_query_requires_retrieval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``validate_config(config, "query")`` rejects a config missing retrieval."""
    monkeypatch.setattr(Path, "exists", lambda self: True)
    config_path = _build_rag_config_yaml(tmp_path, omit="retrieval")
    config = load_config(config_path)
    with pytest.raises(ValueError, match="retrieval"):
        validate_config(config, command="query", settings=Settings())


def test_validate_config_query_requires_generation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``validate_config(config, "query")`` rejects a config missing generation."""
    monkeypatch.setattr(Path, "exists", lambda self: True)
    config_path = _build_rag_config_yaml(tmp_path, omit="generation")
    config = load_config(config_path)
    with pytest.raises(ValueError, match="generation"):
        validate_config(config, command="query", settings=Settings())


def test_validate_config_eval_uses_same_rag_validator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``eval`` validates against the same RAG schema as ``query``."""
    monkeypatch.setattr(Path, "exists", lambda self: True)
    config_path = _build_rag_config_yaml(tmp_path, omit="vector_store")
    config = load_config(config_path)
    with pytest.raises(ValueError, match="vector_store"):
        validate_config(config, command="eval", settings=Settings())


def test_validate_config_query_accepts_complete_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A fully populated RAG config passes ``query`` validation."""
    monkeypatch.setattr(Path, "exists", lambda self: True)
    config_path = _build_rag_config_yaml(tmp_path)
    config = load_config(config_path)
    validate_config(config, command="query", settings=Settings())


def test_validate_config_unknown_command_is_tolerated(tmp_path: Path) -> None:
    """Commands without a registered validator are no-ops, not errors."""
    config_path = _build_rag_config_yaml(tmp_path)
    config = load_config(config_path)
    # No raise — gives us room to wire validators command-by-command.
    validate_config(config, command="not-yet-wired", settings=Settings())
