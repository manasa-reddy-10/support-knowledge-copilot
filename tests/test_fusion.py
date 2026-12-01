from types import SimpleNamespace
import pytest
from src.retrieval.fusion import reciprocal_rank_fusion

def result(text, doc, page):
    return SimpleNamespace(text=text, metadata={"document_id": doc, "page_number": page})

def test_rrf_rewards_results_present_in_both_lists():
    dense = [result("A", "a", 1), result("B", "b", 1)]
    sparse = [result("B", "b", 1), result("C", "c", 1)]
    fused = reciprocal_rank_fusion(dense, sparse, k=0)
    assert fused[0].text == "B"
    assert fused[0].dense_rank == 2
    assert fused[0].sparse_rank == 1

def test_rrf_weights_and_top_k():
    fused = reciprocal_rank_fusion([result("A", "a", 1)], [result("B", "b", 1)], sparse_weight=2, top_k=1)
    assert fused[0].text == "B"

def test_invalid_rrf_settings_raise():
    with pytest.raises(ValueError): reciprocal_rank_fusion([], [], dense_weight=0, sparse_weight=0)
    with pytest.raises(ValueError): reciprocal_rank_fusion([], [], k=-1)

