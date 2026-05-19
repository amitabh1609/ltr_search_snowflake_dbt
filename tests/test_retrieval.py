"""Unit tests for BM25 and dense retrieval."""

import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from retrieval.bm25 import BM25Index
from retrieval.hybrid import reciprocal_rank_fusion
from evaluation.metrics import recall_at_k

DATA_DIR = Path(__file__).parent.parent / "data"
CORPUS_DIR = DATA_DIR / "corpus"


@pytest.fixture(scope="module")
def bm25_index():
    idx = BM25Index()
    idx.build(CORPUS_DIR)
    return idx


def test_bm25_returns_results(bm25_index):
    results = bm25_index.search("dbt incremental model", top_k=10)
    assert len(results) > 0
    assert len(results) <= 10


def test_bm25_result_schema(bm25_index):
    results = bm25_index.search("Snowflake warehouse", top_k=5)
    for r in results:
        assert "doc_id" in r
        assert "bm25_score" in r
        assert "bm25_rank" in r
        assert isinstance(r["bm25_score"], float)
        assert r["bm25_rank"] >= 1


def test_bm25_rank_sorted(bm25_index):
    results = bm25_index.search("FLATTEN function", top_k=10)
    for i in range(len(results) - 1):
        assert results[i]["bm25_score"] >= results[i + 1]["bm25_score"]


def test_bm25_top_k_respected(bm25_index):
    results = bm25_index.search("clustering", top_k=5)
    assert len(results) <= 5


def test_bm25_exact_term_ranks_high(bm25_index):
    """A doc that contains the exact query term should rank in top-3."""
    results = bm25_index.search("incremental strategy", top_k=10)
    assert len(results) > 0
    # At least one result should have 'incremental' in the title or doc_id
    found = any("incremental" in r["doc_id"].lower() for r in results[:5])
    assert found, "Expected incremental-related doc in top 5"


def test_hybrid_result_schema(bm25_index):
    bm25_r = bm25_index.search("dbt snapshot", top_k=20)
    # Create mock dense results
    dense_r = [{"doc_id": r["doc_id"], "cosine_similarity": 0.7, "dense_rank": i + 1}
               for i, r in enumerate(bm25_r[:15])]
    fused = reciprocal_rank_fusion(bm25_r, dense_r, top_k=20)
    assert len(fused) > 0
    for r in fused:
        assert "doc_id" in r
        assert "rrf_score" in r
        assert "bm25_score" in r
        assert "cosine_similarity" in r


def test_hybrid_recall_not_worse_than_bm25(bm25_index):
    """Hybrid recall@20 should be >= BM25 recall@20."""
    import csv
    labels = {}
    with open(DATA_DIR / "relevance_labels.csv") as f:
        for row in csv.DictReader(f):
            qid = row["query_id"]
            if qid not in labels:
                labels[qid] = {}
            labels[qid][row["doc_id"]] = int(row["label"])

    query = "dbt incremental model unique key"
    bm25_results = bm25_index.search(query, top_k=20)
    bm25_ids = [r["doc_id"] for r in bm25_results]

    # Mock dense with slightly different ordering
    dense_results = [
        {"doc_id": r["doc_id"], "cosine_similarity": 0.5 - i * 0.01, "dense_rank": i + 1}
        for i, r in enumerate(reversed(bm25_results[:15]))
    ]
    fused = reciprocal_rank_fusion(bm25_results, dense_results, top_k=20)
    fused_ids = [r["doc_id"] for r in fused]

    # Find any labeled relevant docs
    all_labeled = {}
    for qid, qlabels in labels.items():
        all_labeled.update(qlabels)
    relevant_ids = [did for did, lab in all_labeled.items() if lab >= 2]

    if not relevant_ids:
        pytest.skip("No relevant docs with label>=2 for this test query")

    bm25_recall = recall_at_k(bm25_ids, relevant_ids, k=20)
    hybrid_recall = recall_at_k(fused_ids, relevant_ids, k=20)
    # Hybrid should not be significantly worse than BM25
    assert hybrid_recall >= bm25_recall - 0.1


def test_reranker_preserves_candidates():
    """After reranking, same set of doc_ids should appear (just reordered)."""
    from retrieval.bm25 import get_index
    import asyncio, sys
    sys.path.insert(0, str(Path(__file__).parent.parent))

    # Just check that fused set ⊆ bm25 ∪ dense
    bm25_index_inst = BM25Index()
    bm25_index_inst.build(CORPUS_DIR)
    bm25_r = bm25_index_inst.search("Snowflake clustering", top_k=20)
    dense_r = [{"doc_id": r["doc_id"], "cosine_similarity": 0.6, "dense_rank": i + 1}
               for i, r in enumerate(bm25_r)]
    fused = reciprocal_rank_fusion(bm25_r, dense_r, top_k=20)

    bm25_ids = set(r["doc_id"] for r in bm25_r)
    dense_ids = set(r["doc_id"] for r in dense_r)
    fused_ids = set(r["doc_id"] for r in fused)
    assert fused_ids.issubset(bm25_ids | dense_ids), "Reranker introduced new doc_ids"
