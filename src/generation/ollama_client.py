"""Small Ollama client adapter."""
from __future__ import annotations
from typing import Any
import ollama

class OllamaGenerator:
    def __init__(self, model: str = "llama3.2:1b", host: str = "http://127.0.0.1:11434") -> None:
        self.model = model
        self.client = ollama.Client(host=host)

    def generate(self, prompt: str) -> str:
        if not prompt.strip(): raise ValueError("prompt must not be empty")
        response: Any = self.client.chat(model=self.model, messages=[{"role": "user", "content": prompt}], options={"temperature": 0})
        if hasattr(response, "message"):
            return response.message.content
        return response["message"]["content"]

