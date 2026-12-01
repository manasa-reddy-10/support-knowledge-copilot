"""Load TXT and PDF files into a common document representation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pymupdf

SUPPORTED_EXTENSIONS = {".txt", ".pdf"}


class DocumentLoadError(Exception):
    """Raised when a supported document cannot be loaded safely."""


@dataclass(frozen=True)
class LoadedDocument:
    text: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _validate_path(path: Path) -> Path:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Document does not exist: {path}")
    if not path.is_file():
        raise DocumentLoadError(f"Document path is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document type: {path.suffix}")
    return path


def _document_id(path: Path) -> str:
    return path.stem.lower().replace(" ", "-")


def load_txt(path: Path) -> list[LoadedDocument]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise DocumentLoadError(f"Could not decode TXT as UTF-8: {path}") from error
    except PermissionError as error:
        raise DocumentLoadError(f"Permission denied: {path}") from error
    if not text.strip():
        raise DocumentLoadError(f"TXT file is empty: {path}")
    return [LoadedDocument(text, {
        "document_id": _document_id(path), "source_name": path.name,
        "source_path": str(path), "document_type": "txt", "page_number": None,
    })]


def load_pdf(path: Path) -> list[LoadedDocument]:
    try:
        pdf = pymupdf.open(path)
    except (pymupdf.FileDataError, OSError) as error:
        raise DocumentLoadError(f"Could not open PDF: {path}") from error
    records: list[LoadedDocument] = []
    try:
        for page_index, page in enumerate(pdf):
            text = page.get_text("text")
            if text.strip():
                records.append(LoadedDocument(text, {
                    "document_id": _document_id(path), "source_name": path.name,
                    "source_path": str(path), "document_type": "pdf",
                    "page_number": page_index + 1,
                }))
    finally:
        pdf.close()
    if not records:
        raise DocumentLoadError(
            f"PDF contains no extractable text: {path}; OCR may be required."
        )
    return records


def load_document(path: str | Path) -> list[LoadedDocument]:
    path = _validate_path(Path(path))
    return load_txt(path) if path.suffix.lower() == ".txt" else load_pdf(path)

