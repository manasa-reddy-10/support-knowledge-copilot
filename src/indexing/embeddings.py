"""Generate local embeddings for chunks and user queries."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Sequence
from sentence_transformers import SentenceTransformer
from src.ingestion.chunking import DocumentChunk

@dataclass(frozen=True)
class EmbeddedChunk:
    text: str
    embedding: list[float]
    metadata: dict[str, Any]

class LocalEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device="cpu")

    @property
    def dimension(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self.model.encode(list(texts), convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        return vectors.tolist() if hasattr(vectors, "tolist") else [list(vector) for vector in vectors]

    def embed_chunks(self, chunks: Sequence[DocumentChunk]) -> list[EmbeddedChunk]:
        vectors = self.embed_texts([chunk.text for chunk in chunks])
        return [EmbeddedChunk(chunk.text, vector, chunk.metadata) for chunk, vector in zip(chunks, vectors, strict=True)]

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            raise ValueError("query must not be empty")
        return self.embed_texts([query])[0]

