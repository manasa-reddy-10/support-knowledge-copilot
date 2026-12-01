# Support Knowledge Copilot

A local-first support assistant that answers questions from PDF and TXT documentation using hybrid retrieval and verified citations. The implementation combines dense embeddings, ChromaDB, BM25 keyword retrieval, reciprocal-rank fusion, lexical reranking, Ollama generation, and citation checks behind a Streamlit interface.

## Problem and objectives

Support answers should be grounded in the organization’s documentation and traceable to source pages. This project explores a reproducible local RAG pipeline that:

- ingests PDF/TXT documents with source and page metadata;
- creates cleaned, overlapping chunks;
- retrieves with both semantic and keyword methods;
- fuses and reranks candidates;
- generates a response through a local Ollama model;
- checks whether cited source text supports the response.

## Implemented architecture

```text
PDF/TXT
  -> loader and cleaning
  -> overlapping chunks
  -> sentence-transformer embeddings -> ChromaDB
  -> BM25 keyword index
Question
  -> dense retrieval + BM25 retrieval
  -> reciprocal-rank fusion
  -> lexical reranking
  -> Ollama answer generation
  -> citation parsing and support verification
  -> Streamlit response
```

## Implemented capabilities

- PDF and TXT loading with source/page metadata.
- Text cleaning and overlapping chunking.
- Local `all-MiniLM-L6-v2` embeddings.
- Persistent ChromaDB vector storage.
- Dense semantic retrieval.
- BM25 keyword retrieval.
- Reciprocal Rank Fusion.
- Lightweight lexical reranking.
- Ollama integration for local answer generation.
- Rule-based citation parsing and support verification.
- Evaluation metrics and unit/integration tests.
- Streamlit user interface.

## Technologies

- Python 3.11-compatible code
- Streamlit
- PyMuPDF
- sentence-transformers
- ChromaDB
- rank-bm25
- Ollama Python client
- Pydantic
- pytest

## Repository structure

```text
app.py                    Streamlit entry point
src/ingestion/            Document loading and chunking
src/indexing/             Embeddings and ChromaDB storage
src/retrieval/            Dense, BM25, fusion, and reranking
src/generation/           Prompts, Ollama client, answer generation
src/verification/          Citation parsing and support checks
src/evaluation/            Evaluation metrics
tests/                    Unit and integration tests
docs/                     Architecture and interview notes
data/eval/                Evaluation questions
data/raw/                 Local input placeholder; source documents excluded
storage/                  Local indexes excluded from Git
reports/                  Generated reports excluded from Git
```

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start Ollama separately and make the configured model available locally:

```powershell
ollama serve
ollama list
```

The application uses the local `llama3.2:1b` model for generation. Embedding model files and local indexes are not committed.

## Run the application

```powershell
streamlit run app.py
```

Upload a PDF or TXT document in the Streamlit UI, select document indexing, and ask a question. The interface displays the generated answer, citation checks, and retrieved context.

## Run tests

```powershell
python -m pytest tests -q
```

Verified during preparation with the project virtual environment:

```text
36 passed, 1 warning in 54.33s
```

The tests exercise core ingestion, indexing, retrieval, generation, verification, metrics, logging, and application behavior. A live Ollama-generated-answer demonstration is not required by the automated suite.

## Limitations

- Citation verification is a word-overlap baseline, not formal entailment.
- The reranker is lexical, not a learned cross-encoder.
- BM25 state in the Streamlit session is not a production persistent index.
- Authentication, access control, multi-user isolation, OCR, and document versioning are not implemented.
- The local support PDF and generated evaluation report are excluded from this portfolio repository.
- No evaluation score is claimed beyond the executed test result above.

## Future improvements

- Add document versioning and access control.
- Add OCR for scanned documents.
- Persist BM25 indexes with explicit lifecycle management.
- Add a learned reranker and stronger citation entailment checks.
- Add end-to-end tests against a controlled local Ollama service.
