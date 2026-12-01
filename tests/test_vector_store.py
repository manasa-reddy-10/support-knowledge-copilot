from pathlib import Path
from src.indexing.embeddings import EmbeddedChunk
from src.indexing.vector_store import ChromaVectorStore

def test_chroma_store_upserts_and_searches(tmp_path: Path):
    store = ChromaVectorStore(tmp_path / "chroma", "test_collection")
    store.add_chunks([EmbeddedChunk("reset instructions", [1.0, 0.0], {"document_id": "guide", "chunk_index": 0}), EmbeddedChunk("network instructions", [0.0, 1.0], {"document_id": "guide", "chunk_index": 1})])
    assert store.count() == 2
    result = store.search([0.9, 0.1], top_k=1)
    assert result[0].text == "reset instructions"
    assert result[0].metadata["chunk_index"] == 0

def test_empty_chunks_do_nothing(tmp_path: Path):
    store = ChromaVectorStore(tmp_path / "chroma", "empty_collection")
    store.add_chunks([])
    assert store.count() == 0

