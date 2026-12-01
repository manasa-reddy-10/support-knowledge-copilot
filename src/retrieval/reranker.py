"""Lightweight candidate reranking without another model download."""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Sequence
from .fusion import FusedResult

@dataclass(frozen=True)
class RerankedResult:
    text: str
    metadata: dict
    rerank_score: float
    original_score: float

def _terms(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_/-]+", text.lower()))

class LexicalReranker:
    """Score a small candidate set using query-term coverage and phrase overlap."""

    def score(self, query: str, text: str) -> float:
        query_terms = _terms(query)
        document_terms = _terms(text)
        if not query_terms:
            raise ValueError("query must not be empty")
        coverage = len(query_terms & document_terms) / len(query_terms)
        phrase_bonus = 0.25 if query.lower().strip() in text.lower() else 0.0
        return coverage + phrase_bonus

    def rerank(self, query: str, candidates: Sequence[FusedResult], top_k: int = 5) -> list[RerankedResult]:
        if not query.strip(): raise ValueError("query must not be empty")
        if top_k <= 0: raise ValueError("top_k must be positive")
        ranked = [RerankedResult(c.text, c.metadata, self.score(query, c.text), c.fused_score) for c in candidates]
        return sorted(ranked, key=lambda result: (result.rerank_score, result.original_score), reverse=True)[:top_k]

