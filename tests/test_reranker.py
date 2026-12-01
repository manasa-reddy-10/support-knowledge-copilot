from types import SimpleNamespace
import pytest
from src.retrieval.reranker import LexicalReranker

def candidate(text, score):
    return SimpleNamespace(text=text, metadata={"source": text}, fused_score=score)

def test_reranker_promotes_term_coverage():
    results = LexicalReranker().rerank("reset device", [candidate("network status", 1.0), candidate("reset the device", 0.2)], 2)
    assert results[0].text == "reset the device"

def test_reranker_rejects_invalid_inputs():
    with pytest.raises(ValueError): LexicalReranker().rerank(" ", [], 1)
    with pytest.raises(ValueError): LexicalReranker().rerank("query", [], 0)

