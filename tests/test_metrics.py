import pytest
from src.evaluation.metrics import answer_relevance, context_relevance, faithfulness, mean_reciprocal_rank, precision_at_k, recall_at_k, reciprocal_rank

def test_retrieval_metrics():
    retrieved = ["a", "x", "b"]
    assert precision_at_k(retrieved, {"a", "b"}, 3) == pytest.approx(2 / 3)
    assert recall_at_k(retrieved, {"a", "b"}, 3) == 1.0
    assert reciprocal_rank(retrieved, {"b"}) == pytest.approx(1 / 3)

def test_mrr():
    assert mean_reciprocal_rank([["a"], ["x", "b"]], [{"a"}, {"b"}]) == pytest.approx(0.75)

def test_answer_and_context_relevance():
    assert answer_relevance("Reset the device with the action button", "How do I reset the device?") >= 0.5
    assert context_relevance("reset device", ["network settings", "reset the device"] ) == 1.0

def test_faithfulness():
    class Verdict:
        def __init__(self, supported): self.supported = supported
    assert faithfulness([Verdict(True), Verdict(False)]) == 0.5

