from pathlib import Path
from src.ingestion.chunking import DocumentChunk
from src.indexing.embeddings import EmbeddedChunk
from src.indexing.vector_store import ChromaVectorStore
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever

def chunks():
    return [
        DocumentChunk("error E42 requires a restart", {"id": "a"}),
        DocumentChunk("connect the device to wireless network", {"id": "b"}),
        DocumentChunk("replace the power adapter", {"id": "c"}),
    ]

def test_bm25_finds_exact_error_code():
    result = BM25Retriever(chunks()).search("E42", 1)
    assert result[0].metadata["id"] == "a"

def test_dense_retriever_delegates_to_vector_store(tmp_path: Path):
    class FakeEmbedder:
        def embed_query(self, query): return [1.0, 0.0]
    store = ChromaVectorStore(tmp_path / "db", "dense_test")
    store.add_chunks([EmbeddedChunk("restart", [1.0, 0.0], {"id": "a"}), EmbeddedChunk("network", [0.0, 1.0], {"id": "b"})])
    result = DenseRetriever(FakeEmbedder(), store).search("reset", 1)
    assert result[0].metadata["id"] == "a"

