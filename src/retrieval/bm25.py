"""Keyword retrieval over the same chunks used by dense search."""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Any, Sequence
from rank_bm25 import BM25Okapi
from src.ingestion.chunking import DocumentChunk

@dataclass(frozen=True)
class KeywordSearchResult:
    text: str
    metadata: dict[str, Any]
    score: float

def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_/-]+", text.lower())

class BM25Retriever:
    def __init__(self, chunks: Sequence[DocumentChunk]) -> None:
        if not chunks:
            raise ValueError("chunks must not be empty")
        self.chunks = list(chunks)
        self.index = BM25Okapi([_tokenize(chunk.text) for chunk in self.chunks])

    def search(self, query: str, top_k: int = 5) -> list[KeywordSearchResult]:
        if not query.strip():
            raise ValueError("query must not be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        scores = self.index.get_scores(_tokenize(query))
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)[:top_k]
        return [KeywordSearchResult(self.chunks[i].text, self.chunks[i].metadata, float(score)) for i, score in ranked]

