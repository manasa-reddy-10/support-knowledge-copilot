"""Persistent ChromaDB storage for embedded document chunks."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import chromadb
from .embeddings import EmbeddedChunk

@dataclass(frozen=True)
class VectorSearchResult:
    text: str
    metadata: dict[str, Any]
    distance: float

class ChromaVectorStore:
    def __init__(self, storage_path: str | Path, collection_name: str = "support_chunks") -> None:
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=str(self.storage_path))
        self.collection = client.get_or_create_collection(name=collection_name, configuration={"hnsw": {"space": "cosine"}})

    def add_chunks(self, chunks: Sequence[EmbeddedChunk]) -> None:
        if not chunks: return
        ids = [f"{c.metadata.get('document_id', 'document')}-{c.metadata.get('page_number', 0)}-{c.metadata.get('chunk_index', i)}" for i, c in enumerate(chunks)]
        self.collection.upsert(ids=ids, embeddings=[c.embedding for c in chunks], documents=[c.text for c in chunks], metadatas=[c.metadata for c in chunks])

    def count(self) -> int:
        return self.collection.count()

    def search(self, query_embedding: Sequence[float], top_k: int = 5) -> list[VectorSearchResult]:
        if top_k <= 0: raise ValueError("top_k must be positive")
        if not query_embedding: raise ValueError("query_embedding must not be empty")
        if self.count() == 0: return []
        result = self.collection.query(query_embeddings=[list(query_embedding)], n_results=min(top_k, self.count()), include=["documents", "metadatas", "distances"])
        return [VectorSearchResult(text, metadata or {}, distance) for text, metadata, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True)]

