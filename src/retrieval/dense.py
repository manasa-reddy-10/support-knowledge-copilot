"""Dense semantic retrieval using the Phase 5 vector store."""
from __future__ import annotations
from src.indexing.embeddings import LocalEmbedder
from src.indexing.vector_store import ChromaVectorStore, VectorSearchResult

class DenseRetriever:
    def __init__(self, embedder: LocalEmbedder, store: ChromaVectorStore) -> None:
        self.embedder = embedder
        self.store = store

    def search(self, query: str, top_k: int = 5) -> list[VectorSearchResult]:
        if not query.strip():
            raise ValueError("query must not be empty")
        return self.store.search(self.embedder.embed_query(query), top_k)

