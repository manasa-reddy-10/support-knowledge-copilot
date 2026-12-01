from pathlib import Path
import pymupdf
import pytest
from src.ingestion import create_chunks, load_document
from src.indexing import ChromaVectorStore
from src.retrieval import BM25Retriever, DenseRetriever, LexicalReranker, reciprocal_rank_fusion
from src.indexing.embeddings import EmbeddedChunk
from src.verification import verify_citations

def test_complete_retrieval_and_verification_flow(tmp_path: Path):
    source = tmp_path / "guide.pdf"
    pdf = pymupdf.open(); page = pdf.new_page(); page.insert_text((72, 72), "Hold the action button for twelve seconds to reset the device."); pdf.save(source); pdf.close()
    documents = load_document(source)
    chunks = create_chunks(documents, chunk_size=20, overlap=3)
    store = ChromaVectorStore(tmp_path / "db", "integration")
    store.add_chunks([EmbeddedChunk(c.text, [1.0, 0.0], c.metadata) for c in chunks])
    dense = DenseRetriever(type("Embedder", (), {"embed_query": lambda self, query: [1.0, 0.0]})(), store).search("reset", 2)
    sparse = BM25Retriever(chunks).search("reset", 2)
    fused = reciprocal_rank_fusion(dense, sparse)
    reranked = LexicalReranker().rerank("reset device", fused, 1)
    verdict = verify_citations("Hold the action button for twelve seconds. [SOURCE 1]", [reranked[0].text])[0]
    assert reranked and verdict.supported

def test_invalid_document_cases_are_explicit(tmp_path: Path):
    unsupported = tmp_path / "notes.md"; unsupported.write_text("text", encoding="utf-8")
    with pytest.raises(ValueError): load_document(unsupported)

