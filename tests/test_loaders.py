from pathlib import Path

import pymupdf
import pytest

from src.ingestion.loaders import DocumentLoadError, load_document


def test_load_txt_returns_text_and_metadata(tmp_path: Path) -> None:
    source = tmp_path / "faq.txt"
    source.write_text("Reset the device from Settings.", encoding="utf-8")
    records = load_document(source)
    assert len(records) == 1
    assert records[0].metadata["document_type"] == "txt"
    assert records[0].metadata["page_number"] is None


def test_load_pdf_returns_one_record_per_text_page(tmp_path: Path) -> None:
    source = tmp_path / "guide.pdf"
    pdf = pymupdf.open()
    for text in ["First page", "Second page"]:
        page = pdf.new_page()
        page.insert_text((72, 72), text)
    pdf.save(source)
    pdf.close()
    records = load_document(source)
    assert [r.metadata["page_number"] for r in records] == [1, 2]


def test_missing_file_raises_file_not_found() -> None:
    with pytest.raises(FileNotFoundError):
        load_document("missing.txt")


def test_unsupported_extension_raises_value_error(tmp_path: Path) -> None:
    source = tmp_path / "notes.md"
    source.write_text("Not supported", encoding="utf-8")
    with pytest.raises(ValueError):
        load_document(source)


def test_empty_txt_raises_load_error(tmp_path: Path) -> None:
    source = tmp_path / "empty.txt"
    source.write_text("   ", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="empty"):
        load_document(source)

