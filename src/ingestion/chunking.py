"""Clean loaded text and split it into metadata-preserving chunks."""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Any, Iterable
from .loaders import LoadedDocument

@dataclass(frozen=True)
class DocumentChunk:
    text: str
    metadata: dict[str, Any]

def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()

def chunk_text(text: str, chunk_size: int = 100, overlap: int = 20) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")
    words = clean_text(text).split()
    chunks = []
    step = chunk_size - overlap
    for start in range(0, len(words), step):
        current = words[start:start + chunk_size]
        if current:
            chunks.append(" ".join(current))
        if start + chunk_size >= len(words):
            break
    return chunks

def create_chunks(documents: Iterable[LoadedDocument], chunk_size: int = 100, overlap: int = 20) -> list[DocumentChunk]:
    chunks = []
    for document in documents:
        for index, text in enumerate(chunk_text(document.text, chunk_size, overlap)):
            chunks.append(DocumentChunk(text, {**document.metadata, "chunk_index": index, "chunk_size": chunk_size, "chunk_overlap": overlap}))
    return chunks

