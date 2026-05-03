"""Regression tests for the per-tenant ``Settings`` propagation contract.

Issue #19: a backend service that constructs ``Xrag(settings=tenant_settings)``
must have those credentials honoured by every nested client. The
load-bearing instance is the Qdrant API key — it is read inside
``Xrag._get_qdrant_client`` and historically was fetched from the
process-wide ``get_settings()`` global, ignoring whatever the caller
passed.

The test below pins that contract: a tenant-supplied Qdrant key
reaches the underlying ``QdrantClient`` constructor.
"""

from __future__ import annotations

from unittest.mock import patch

from xrag import Xrag
from xrag.config.settings import Settings


def test_xrag_constructor_settings_reaches_qdrant_client() -> None:
    """A per-tenant Qdrant API key supplied to ``Xrag(settings=...)`` must
    be passed to the underlying ``QdrantClient``.

    Asserts the load-bearing seam from issue #19: the public boundary
    parameter is honoured all the way down to the internal HTTP client.
    """
    tenant_settings = Settings(qdrant_api_key="tenant-key")

    client = Xrag(qdrant_url="http://example:6333", settings=tenant_settings)

    with patch("qdrant_client.QdrantClient") as fake_ctor:
        fake_ctor.return_value = object()
        client._get_qdrant_client()

    fake_ctor.assert_called_once()
    kwargs = fake_ctor.call_args.kwargs
    assert kwargs.get("api_key") == "tenant-key"


def test_xrag_constructs_without_settings_kwarg() -> None:
    """The boundary is asymmetric: casual ``Xrag(...)`` with no ``settings``
    kwarg still constructs by falling back to ``get_settings()``.

    This protects the single-tenant CLI / REPL path (issue #19, stories
    #5 and #17): users with a working ``.env`` shouldn't need to pass
    ``settings=`` for a one-liner construction.
    """
    client = Xrag(qdrant_path=":memory:")

    assert isinstance(client._settings, Settings)


def test_run_ingest_threads_settings_to_chunk_prepare(monkeypatch, tmp_path) -> None:
    """``IngestRequest(settings=...)`` propagates the same instance through
    to every stage's pipeline function.

    Pins issue #19 story #2: a backend supplying tenant settings at the
    top of the request must see those settings reach the inner stages
    (here, ``run_chunk_prepare_pipeline``) — proving the deepening, not
    just the entry-point contract, holds.
    """
    from xrag.config.models import (
        AppConfig,
        PipelineConfig,
        ProviderConfig,
        SourceConfig,
    )
    from xrag.models.ingest import IngestRequest
    from xrag.pipelines.ingest import run_ingest

    source = tmp_path / "doc.txt"
    source.write_text("hi")
    config = AppConfig(
        pipeline=PipelineConfig(
            name="t", mode="full", stages=["chunk"], artifact_dir=str(tmp_path)
        ),
        sources=[SourceConfig(path=source, doc_id="d")],
        parser=ProviderConfig(provider="unstructured", options={}),
        chunker=ProviderConfig(provider="section_table", options={}),
    )

    # Pre-seed the parser+preprocess artifacts so chunk-only resume hits chunk_prepare.
    out_dir = tmp_path / "out"
    (out_dir / "normalized").mkdir(parents=True)
    (out_dir / "normalized" / "elements.json").write_text("{}")
    (out_dir / "chunked").mkdir(parents=True)

    captured: dict = {}

    def spy_chunk_prepare(*args, **kwargs):
        captured["settings"] = kwargs.get("settings")
        from xrag.models.result import ChunkPrepareResult

        return ChunkPrepareResult(
            input_path="x",
            output_dir=str(out_dir / "chunked"),
            chunks_path=str(out_dir / "chunked" / "chunks.json"),
            document_count=0,
            chunk_count=0,
            chunker_provider="section_table",
            enrichment_steps=[],
        )

    monkeypatch.setattr("xrag.pipelines.ingest.run_chunk_prepare_pipeline", spy_chunk_prepare)

    tenant_settings = Settings(qdrant_api_key="tenant-key")
    run_ingest(IngestRequest(config=config, output_dir=out_dir, settings=tenant_settings))

    assert captured["settings"] is tenant_settings
