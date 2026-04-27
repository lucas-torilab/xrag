from __future__ import annotations

from pathlib import Path

import pytest

from xrag.core.convert.factory import build_converter
from xrag.core.convert.libreoffice import LibreOfficeConverter
from xrag.pipelines.convert import run_convert_pipeline


def test_build_converter_returns_libreoffice_for_docx_to_pdf() -> None:
    """Build the DOCX-to-PDF converter."""
    converter = build_converter("docx", "pdf")

    assert isinstance(converter, LibreOfficeConverter)


def test_build_converter_rejects_unsupported_formats() -> None:
    """Reject unsupported conversion format pairs."""
    with pytest.raises(ValueError, match="unsupported conversion"):
        build_converter("pdf", "docx")


def test_run_convert_pipeline_returns_output_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Run conversion pipeline with a mocked converter."""

    class FakeConverter:
        """Fake converter used for fast unit tests."""

        def run(self, input_path: Path, output_path: Path) -> Path:
            """Return the output path without external conversion.

            Args:
                input_path: Mocked source path.
                output_path: Mocked destination path.

            Returns:
                Output path.
            """
            output_path.write_text("pdf")
            return output_path

    input_path = tmp_path / "sample.docx"
    input_path.write_text("docx")
    output_path = tmp_path / "sample.pdf"

    monkeypatch.setattr("xrag.pipelines.convert.build_converter", lambda **_: FakeConverter())

    result = run_convert_pipeline("docx", "pdf", input_path=input_path, output_path=output_path)

    assert result == output_path
    assert output_path.exists()


def test_libreoffice_converter_requires_binary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Fail clearly when LibreOffice is not installed."""
    input_path = tmp_path / "sample.docx"
    input_path.write_text("docx")
    output_path = tmp_path / "sample.pdf"

    monkeypatch.setattr("xrag.core.convert.libreoffice.shutil.which", lambda _: None)

    with pytest.raises(RuntimeError, match="LibreOffice is required"):
        LibreOfficeConverter().run(input_path=input_path, output_path=output_path)
