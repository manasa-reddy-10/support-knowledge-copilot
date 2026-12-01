"""Prompt construction for grounded support answers."""
from __future__ import annotations
from typing import Sequence

def build_rag_prompt(question: str, contexts: Sequence[str]) -> str:
    if not question.strip(): raise ValueError("question must not be empty")
    context_text = "\n\n".join(f"[SOURCE {i}]\n{text}" for i, text in enumerate(contexts, 1))
    return f"""You are a support knowledge assistant. Answer only from the context below.
If the context does not contain the answer, say: I could not find enough information in the provided documents.
Do not invent steps, facts, or citations. Cite supporting passages as [SOURCE n].

CONTEXT:
{context_text or '[No context was retrieved.]'}

QUESTION:
{question}

ANSWER:"""

