"""Verify Xrag._build_app_config emits the right vector-store options
for both ``qdrant_url`` (server mode) and ``qdrant_path`` (local file
mode). Bug regression: prior version always emitted ``url`` even when
the client was constructed with ``qdrant_path=...``, breaking ingest
in local-file mode."""

from __future__ import annotations

from xrag import Xrag


def _client_url() -> Xrag:
    return Xrag(
        qdrant_url="http://my-server:6333",
        embedding="openai:text-embedding-3-small",
        generation=None,
    )


def _client_path(tmp_path) -> Xrag:
    return Xrag(
        qdrant_path=str(tmp_path / "qdrant_db"),
        embedding="openai:text-embedding-3-small",
        generation=None,
    )


def test_app_config_url_mode_has_url_no_path() -> None:
    from xrag.config.models import SourceConfig

    c = _client_url()
    cfg = c._build_app_config(
        tenant_id="dev",
        collection="ir",
        sources=[SourceConfig(path="/tmp/x.docx", doc_id="doc_1")],
    )
    opts = cfg.vector_store.options
    assert opts["url"] == "http://my-server:6333"
    assert "path" not in opts


def test_app_config_path_mode_has_path_no_url(tmp_path) -> None:
    from xrag.config.models import SourceConfig

    c = _client_path(tmp_path)
    cfg = c._build_app_config(
        tenant_id="dev",
        collection="ir",
        sources=[SourceConfig(path="/tmp/x.docx", doc_id="doc_1")],
    )
    opts = cfg.vector_store.options
    assert opts["path"] == str(tmp_path / "qdrant_db")
    assert "url" not in opts
    assert opts["collection_name"] == "ir"


def test_app_config_default_artifact_dir_falls_back_to_tempdir() -> None:
    """Default-constructed Xrag (no artifacts_dir set) must still produce a
    usable AppConfig — _build_app_config used to pass None into
    PipelineConfig.artifact_dir which fails Pydantic validation."""
    from xrag.config.models import SourceConfig

    c = _client_url()
    cfg = c._build_app_config(
        tenant_id="dev",
        collection="ir",
        sources=[SourceConfig(path="/tmp/x.docx", doc_id="doc_1")],
    )
    # PipelineConfig.artifact_dir is a required Path with a default; the
    # client's resolution layer must always produce a real path.
    assert cfg.pipeline.artifact_dir is not None
    assert str(cfg.pipeline.artifact_dir).startswith("/")


def test_app_config_per_call_artifact_dir_wins(tmp_path) -> None:
    from xrag.config.models import SourceConfig

    c = _client_url()  # no client-level artifacts_dir
    cfg = c._build_app_config(
        tenant_id="dev",
        collection="ir",
        sources=[SourceConfig(path="/tmp/x.docx", doc_id="doc_1")],
        artifact_dir=tmp_path / "explicit",
    )
    assert str(cfg.pipeline.artifact_dir) == str(tmp_path / "explicit")


def test_resolve_artifact_dir_creates_ephemeral_dirs() -> None:
    """Default artifact resolution creates a fresh ephemeral dir per call."""
    c = _client_url()
    a, a_ephemeral = c._resolve_artifact_dir(None)
    b, b_ephemeral = c._resolve_artifact_dir(None)
    assert a != b
    assert a_ephemeral is True
    assert b_ephemeral is True


def test_from_app_config_accepts_path_only(tmp_path) -> None:
    """from_app_config used to require a URL; local-file mode now works."""
    from xrag.config.models import (
        AppConfig,
        PipelineConfig,
        ProviderConfig,
        RetrievalConfig,
        SourceConfig,
    )

    cfg = AppConfig(
        pipeline=PipelineConfig(name="t", mode="full", artifact_dir=tmp_path),
        sources=[SourceConfig(path="/tmp/x.docx", doc_id="doc_1")],
        parser=ProviderConfig(provider="unstructured_local", options={}),
        chunker=ProviderConfig(provider="section_table", options={}),
        embedding=ProviderConfig(
            provider="openai", options={"model": "text-embedding-3-small"}
        ),
        vector_store=ProviderConfig(
            provider="qdrant",
            options={"path": str(tmp_path / "qdrant_db"), "collection_name": "ir"},
        ),
        retrieval=RetrievalConfig(provider="hybrid", options={"top_k": 5}),
    )
    c = Xrag.from_app_config(cfg)
    assert c._qdrant_path == tmp_path / "qdrant_db"
    assert c._qdrant_url is None


def test_from_app_config_forwards_parser_chunker_enrichment_artifacts_tracing(
    tmp_path,
) -> None:
    """All client-level fields on AppConfig must round-trip into the
    resulting Xrag instance — not just embedding/qdrant. Regression:
    earlier versions silently dropped parser/chunker/enrichment/
    artifacts_dir/tracing."""
    from xrag.config.models import (
        AppConfig,
        EnrichmentConfig,
        PipelineConfig,
        ProviderConfig,
        RetrievalConfig,
        SourceConfig,
    )

    cfg = AppConfig(
        pipeline=PipelineConfig(
            name="t",
            mode="full",
            artifact_dir=tmp_path / "from_yaml_artifacts",
        ),
        sources=[SourceConfig(path="/tmp/x.docx", doc_id="doc_1")],
        parser=ProviderConfig(
            provider="unstructured_local",
            options={"strategy": "hi_res", "workers": 4},
        ),
        chunker=ProviderConfig(
            provider="section_token", options={"max_tokens": 600}
        ),
        embedding=ProviderConfig(
            provider="openai", options={"model": "text-embedding-3-small"}
        ),
        vector_store=ProviderConfig(
            provider="qdrant",
            options={"url": "http://my-server:6333", "collection_name": "ir"},
        ),
        retrieval=RetrievalConfig(provider="hybrid", options={"top_k": 7}),
        enrichment=EnrichmentConfig(pipeline=["auto_keywords"], options={}),
        tracing=ProviderConfig(provider="langsmith", options={"model": "xrag"}),
    )
    c = Xrag.from_app_config(cfg)
    # Parser / chunker preserved with all options intact (not round-tripped
    # through the v0.2 string form).
    assert c._parser_cfg.provider == "unstructured_local"
    assert c._parser_cfg.options["strategy"] == "hi_res"
    assert c._parser_cfg.options["workers"] == 4
    assert c._chunker_cfg.provider == "section_token"
    assert c._chunker_cfg.options["max_tokens"] == 600
    # Enrichment pipeline forwarded (single-stage, not the default tuple).
    assert c._enrichment == ("auto_keywords",)
    # Artifacts dir + tracing wired through.
    assert c._artifacts_dir == tmp_path / "from_yaml_artifacts"
    assert c._tracing_cfg is not None
    assert c._tracing_cfg.provider == "langsmith"


def test_from_app_config_disabled_enrichment_propagates(tmp_path) -> None:
    """Empty enrichment.pipeline ⇒ disabled (three-way semantics);
    must not silently fall back to the client default."""
    from xrag.config.models import (
        AppConfig,
        EnrichmentConfig,
        PipelineConfig,
        ProviderConfig,
        RetrievalConfig,
        SourceConfig,
    )

    cfg = AppConfig(
        pipeline=PipelineConfig(name="t", mode="full", artifact_dir=tmp_path),
        sources=[SourceConfig(path="/tmp/x.docx", doc_id="doc_1")],
        parser=ProviderConfig(provider="unstructured_local", options={}),
        chunker=ProviderConfig(provider="section_table", options={}),
        embedding=ProviderConfig(
            provider="openai", options={"model": "text-embedding-3-small"}
        ),
        vector_store=ProviderConfig(
            provider="qdrant", options={"url": "http://x:6333", "collection_name": "ir"}
        ),
        retrieval=RetrievalConfig(provider="hybrid", options={"top_k": 5}),
        enrichment=EnrichmentConfig(pipeline=[], options={}),
    )
    c = Xrag.from_app_config(cfg)
    assert c._enrichment == ()
