from __future__ import annotations

from pathlib import Path

import pytest

from xrag.config.models import SourceConfig
from xrag.core.parser.unstructured_local import UnstructuredLocalParser


def _write_docx(path: Path, paragraphs: list[str]) -> None:
    """Write a minimal docx file using python-docx."""
    from docx import Document

    doc = Document()
    for para in paragraphs:
        doc.add_paragraph(para)
    doc.save(str(path))


def test_local_parser_parses_docx_natively(tmp_path: Path) -> None:
    """partition_docx returns dict-shaped elements for native docx text."""
    docx_path = tmp_path / "tiny.docx"
    _write_docx(docx_path, ["Hello world.", "Second paragraph here."])

    parser = UnstructuredLocalParser()
    bundle = parser.run(
        sources=[SourceConfig(path=docx_path, doc_id="tiny")],
        options={"strategy": "fast", "workers": 1},
    )

    assert "tiny" in bundle.raw_outputs
    elements = bundle.raw_outputs["tiny"]
    assert isinstance(elements, list)
    assert len(elements) >= 2
    texts = [el.get("text", "") for el in elements]
    assert any("Hello world" in t for t in texts)
    assert bundle.source_metadata[0].provider == "unstructured_local"
    assert bundle.source_metadata[0].status == "COMPLETED"


def test_local_parser_workers_override(tmp_path: Path) -> None:
    """Multi-source runs honor the workers option without errors."""
    pytest.importorskip("docx")

    sources: list[SourceConfig] = []
    for i in range(3):
        p = tmp_path / f"doc{i}.docx"
        _write_docx(p, [f"Document {i} body."])
        sources.append(SourceConfig(path=p, doc_id=f"doc{i}"))

    parser = UnstructuredLocalParser()
    bundle = parser.run(sources=sources, options={"strategy": "fast", "workers": 2})

    assert set(bundle.raw_outputs.keys()) == {"doc0", "doc1", "doc2"}
    for doc_id in bundle.raw_outputs:
        assert len(bundle.raw_outputs[doc_id]) >= 1


def test_local_parser_serial_path_when_workers_one(tmp_path: Path) -> None:
    """workers=1 takes the in-process path and still produces correct output."""
    docx_path = tmp_path / "serial.docx"
    _write_docx(docx_path, ["Serial path content."])

    parser = UnstructuredLocalParser()
    bundle = parser.run(
        sources=[SourceConfig(path=docx_path, doc_id="serial")],
        options={"workers": 1},
    )

    assert bundle.raw_outputs["serial"]
