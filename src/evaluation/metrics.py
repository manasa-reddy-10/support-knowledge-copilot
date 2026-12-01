"""Small, testable metrics for retrieval and grounded-answer evaluation."""
from __future__ import annotations
import re
from typing import Iterable, Sequence

def precision_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0: raise ValueError("k must be positive")
    selected = list(retrieved[:k])
    return sum(item in relevant for item in selected) / k

def recall_at_k(retrieved: Sequence[str], relevant: set[str], k: int) -> float:
    if k <= 0: raise ValueError("k must be positive")
    if not relevant: return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)

def reciprocal_rank(retrieved: Sequence[str], relevant: set[str]) -> float:
    for rank, item in enumerate(retrieved, 1):
        if item in relevant: return 1.0 / rank
    return 0.0

def mean_reciprocal_rank(ranked_lists: Iterable[Sequence[str]], relevant_sets: Iterable[set[str]]) -> float:
    scores = [reciprocal_rank(items, relevant) for items, relevant in zip(ranked_lists, relevant_sets, strict=True)]
    return sum(scores) / len(scores) if scores else 0.0

def token_overlap(left: str, right: str) -> float:
    left_words = set(re.findall(r"[a-z0-9]+", left.lower()))
    right_words = set(re.findall(r"[a-z0-9]+", right.lower()))
    return len(left_words & right_words) / len(left_words) if left_words else 0.0

def faithfulness(verdicts: Sequence[object]) -> float:
    return sum(bool(verdict.supported) for verdict in verdicts) / len(verdicts) if verdicts else 0.0

def answer_relevance(answer: str, question: str) -> float:
    return token_overlap(question, answer)

def context_relevance(question: str, contexts: Sequence[str]) -> float:
    return max((token_overlap(question, context) for context in contexts), default=0.0)

