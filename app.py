"""Streamlit interface for the Support Knowledge Copilot."""
from __future__ import annotations

import json
from pathlib import Path
import streamlit as st

from src.ingestion import create_chunks, load_document
from src.indexing import ChromaVectorStore, LocalEmbedder
from src.retrieval import BM25Retriever, DenseRetriever, LexicalReranker, reciprocal_rank_fusion
from src.generation import AnswerGenerator, OllamaGenerator
from src.verification import verify_citations

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
VECTOR_DIR = PROJECT_ROOT / "storage" / "chroma"

st.set_page_config(page_title="Support Knowledge Copilot", page_icon="📚", layout="wide")
st.title("📚 Support Knowledge Copilot")
st.caption("Local document loading, hybrid retrieval, grounded generation, and citation checks")

if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "embedder" not in st.session_state:
    st.session_state.embedder = None

with st.sidebar:
    st.header("Document ingestion")
    uploaded = st.file_uploader("Upload PDF or TXT", type=["pdf", "txt"])
    if st.button("Index document", disabled=uploaded is None):
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        target = RAW_DIR / uploaded.name
        target.write_bytes(uploaded.getvalue())
        with st.spinner("Loading, chunking, embedding, and indexing..."):
            documents = load_document(target)
            chunks = create_chunks(documents)
            if st.session_state.embedder is None:
                st.session_state.embedder = LocalEmbedder()
            embedded = st.session_state.embedder.embed_chunks(chunks)
            store = ChromaVectorStore(VECTOR_DIR, "support_chunks")
            store.add_chunks(embedded)
            st.session_state.chunks.extend(chunks)
        st.success(f"Indexed {len(chunks)} chunks from {uploaded.name}.")

    st.header("Evaluation")
    eval_path = PROJECT_ROOT / "data" / "eval" / "golden_questions.json"
    if eval_path.exists():
        with st.expander("Golden questions"):
            st.json(json.loads(eval_path.read_text(encoding="utf-8")))

st.header("Ask a support question")
question = st.text_input("Question", placeholder="How do I reset the device?")
if st.button("Ask", disabled=not question.strip()):
    if not st.session_state.chunks:
        st.warning("Index at least one document first.")
    else:
        with st.spinner("Searching and generating..."):
            embedder = st.session_state.embedder or LocalEmbedder()
            store = ChromaVectorStore(VECTOR_DIR, "support_chunks")
            dense = DenseRetriever(embedder, store).search(question, top_k=10)
            sparse = BM25Retriever(st.session_state.chunks).search(question, top_k=10)
            fused = reciprocal_rank_fusion(dense, sparse, top_k=10)
            reranked = LexicalReranker().rerank(question, fused, top_k=5)
            contexts = [result.text for result in reranked]
            try:
                answer = AnswerGenerator(OllamaGenerator()).answer(question, contexts)
                verdicts = verify_citations(answer, contexts)
            except Exception as error:
                answer = f"The retrieval pipeline succeeded, but Ollama could not generate an answer: {error}"
                verdicts = []

        st.subheader("Answer")
        st.write(answer)
        if verdicts:
            st.subheader("Citation checks")
            for verdict in verdicts:
                icon = "✅" if verdict.supported else "⚠️"
                st.write(f"{icon} {verdict.reason} (overlap={verdict.overlap:.2f})")
        with st.expander("Retrieved context"):
            for index, result in enumerate(reranked, 1):
                st.markdown(f"**{index}.** `{result.metadata}` — rerank score `{result.rerank_score:.3f}`")
                st.write(result.text)

