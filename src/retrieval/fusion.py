"""Fuse dense and sparse ranked results with Reciprocal Rank Fusion."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Iterable

@dataclass(frozen=True)
class FusedResult:
    text: str
    metadata: dict[str, Any]
    fused_score: float
    dense_rank: int | None
    sparse_rank: int | None

def _key(result: Any) -> str:
    metadata = result.metadata
    identity = (metadata.get("document_id"), metadata.get("page_number"), metadata.get("chunk_index"))
    return "|".join(map(str, identity)) if any(value is not None for value in identity) else result.text

def reciprocal_rank_fusion(
    dense_results: Iterable[Any], sparse_results: Iterable[Any], *,
    dense_weight: float = 1.0, sparse_weight: float = 1.0, k: int = 60,
    top_k: int | None = None,
) -> list[FusedResult]:
    """Merge ranked lists using weight / (k + rank), where rank starts at 1."""
    if dense_weight < 0 or sparse_weight < 0:
        raise ValueError("weights must be non-negative")
    if dense_weight == 0 and sparse_weight == 0:
        raise ValueError("at least one weight must be positive")
    if k < 0:
        raise ValueError("k must be non-negative")
    entries: dict[str, dict[str, Any]] = {}
    for source, results, weight in (("dense", dense_results, dense_weight), ("sparse", sparse_results, sparse_weight)):
        for rank, result in enumerate(results, 1):
            key = _key(result)
            entry = entries.setdefault(key, {"text": result.text, "metadata": result.metadata, "score": 0.0, "dense_rank": None, "sparse_rank": None})
            entry["score"] += weight / (k + rank)
            entry[f"{source}_rank"] = rank
    ranked = sorted(entries.values(), key=lambda entry: entry["score"], reverse=True)
    if top_k is not None:
        if top_k <= 0: raise ValueError("top_k must be positive")
        ranked = ranked[:top_k]
    return [FusedResult(e["text"], e["metadata"], e["score"], e["dense_rank"], e["sparse_rank"]) for e in ranked]

