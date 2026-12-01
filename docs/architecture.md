# Architecture Overview

## Ingestion

```text
source file → LoadedDocument → cleaned text → DocumentChunk → EmbeddedChunk → ChromaDB
```

The same chunks feed the in-memory BM25 index. Metadata carries document ID, source name, page number, and chunk index.

## Question answering

```text
question → embedding → dense search ┐
question → token search → BM25      ├→ RRF → reranker → context → Ollama
                                    └→ citation verifier → final response
```

## Design principles

1. Keep dense and sparse retrieval over the same chunk identities.
2. Preserve provenance from ingestion through answer verification.
3. Separate retrieval, generation, and verification so each can be tested.
4. Refuse unsupported questions instead of fabricating evidence.

