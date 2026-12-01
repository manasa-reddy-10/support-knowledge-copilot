"""Generate grounded answers from reranked context."""
from __future__ import annotations
from typing import Sequence
from .ollama_client import OllamaGenerator
from .prompts import build_rag_prompt

class AnswerGenerator:
    def __init__(self, llm: OllamaGenerator) -> None:
        self.llm = llm

    def answer(self, question: str, contexts: Sequence[str]) -> str:
        prompt = build_rag_prompt(question, contexts)
        return self.llm.generate(prompt)

