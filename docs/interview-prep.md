# Interview Preparation

## One-minute explanation

I built a local-first support knowledge copilot. It loads PDF and TXT documentation, preserves source and page metadata, cleans and chunks the text, embeds chunks locally, and stores them in ChromaDB. For each question it combines dense semantic retrieval with BM25 keyword retrieval using RRF, reranks the candidates, sends grounded context to Ollama, and checks whether generated citations support the claims. I measured the code with unit and integration tests and documented the limitations of lexical verification.

## Key trade-offs

- Local Ollama improves privacy and cost but has lower capacity than hosted models.
- ChromaDB is simple for local persistence; Qdrant or pgvector may be stronger production choices.
- Hybrid retrieval covers both paraphrases and exact identifiers.
- The current reranker is transparent and lightweight but less capable than a cross-encoder.
- Citation overlap is explainable but weaker than semantic entailment.

## Questions to practice

1. Why use dense and sparse retrieval together?
2. Why preserve page metadata?
3. Why use RRF instead of adding raw scores?
4. What happens when the answer is absent from the documents?
5. How would you improve citation verification in production?
6. How would you evaluate a no-answer question?

