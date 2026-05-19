"""Unit tests for ranking metric functions — must pass before any evaluation."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import math
from evaluation.metrics import ndcg_at_k, mrr_at_k, recall_at_k, bootstrap_ci


# ── NDCG ─────────────────────────────────────────────────────────────────────

def test_ndcg_perfect_ranking():
    # Sorted descending → NDCG = 1.0
    scores = [3, 2, 1, 0]
    assert ndcg_at_k(scores, k=4) == pytest.approx(1.0)


def test_ndcg_worst_ranking():
    # Reverse sorted → NDCG << 1.0
    scores = [0, 0, 0, 3]
    assert ndcg_at_k(scores, k=4) < 0.5


def test_ndcg_all_zeros():
    # No relevant docs → NDCG = 0.0
    assert ndcg_at_k([0, 0, 0], k=3) == 0.0


def test_ndcg_known_value():
    # Hand-computed: DCG([3,2,1]) = (2^3-1)/log2(2) + (2^2-1)/log2(3) + (2^1-1)/log2(4)
    #                             = 7/1 + 3/1.585 + 1/2 = 7 + 1.893 + 0.5 = 9.393
    # IDCG = 9.393 (already sorted), so NDCG = 1.0
    assert ndcg_at_k([3, 2, 1], k=3) == pytest.approx(1.0)


def test_ndcg_k_truncates():
    # k=1 only considers first element
    scores = [0, 3, 3, 3]
    val = ndcg_at_k(scores, k=1)
    # Ideal: 3 at rank 1 → DCG=7, IDCG=7 → NDCG=1 if best is 3, but retrieved is 0
    assert val == pytest.approx(0.0)


def test_ndcg_partial_relevance():
    # [2, 0, 3] — not perfectly sorted
    scores = [2, 0, 3]
    val = ndcg_at_k(scores, k=3)
    # IDCG = DCG([3,2,0]) = 7/1 + 3/log2(3) + 0 = 7 + 1.893 = 8.893
    # DCG  = DCG([2,0,3]) = 3/1 + 0 + 7/log2(4) = 3 + 0 + 3.5 = 6.5
    # NDCG ≈ 6.5 / 8.893 ≈ 0.731
    assert 0.70 < val < 0.80


# ── MRR ──────────────────────────────────────────────────────────────────────

def test_mrr_first_relevant():
    assert mrr_at_k([3, 0, 0, 0], k=4, threshold=2) == pytest.approx(1.0)


def test_mrr_third_relevant():
    assert mrr_at_k([0, 0, 3, 0], k=4, threshold=2) == pytest.approx(1 / 3)


def test_mrr_no_relevant():
    assert mrr_at_k([0, 1, 0, 1], k=4, threshold=2) == pytest.approx(0.0)


def test_mrr_threshold_respected():
    # Label=1 does not satisfy threshold=2
    assert mrr_at_k([1, 1, 2], k=3, threshold=2) == pytest.approx(1 / 3)


# ── Recall@K ─────────────────────────────────────────────────────────────────

def test_recall_at_k_perfect():
    retrieved = ["a", "b", "c"]
    relevant = ["a", "b", "c"]
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(1.0)


def test_recall_at_k_partial():
    retrieved = ["a", "b", "c", "d"]
    relevant = ["a", "c", "e"]
    # top-3 retrieved: a, b, c → found a, c → 2/3
    assert recall_at_k(retrieved, relevant, k=3) == pytest.approx(2 / 3)


def test_recall_at_k_zero():
    assert recall_at_k(["x", "y"], ["a", "b"], k=2) == pytest.approx(0.0)


def test_recall_at_k_empty_relevant():
    assert recall_at_k(["a", "b"], [], k=2) == pytest.approx(0.0)


# ── Bootstrap CI ─────────────────────────────────────────────────────────────

def test_bootstrap_ci_coverage():
    # True mean of uniform [0,1] = 0.5; CI should contain true mean
    import random
    rng = random.Random(0)
    scores = [rng.random() for _ in range(200)]
    true_mean = sum(scores) / len(scores)
    mean, lo, hi = bootstrap_ci(scores, n_iterations=2000, ci=0.95)
    assert lo <= true_mean <= hi


def test_bootstrap_ci_returns_mean():
    scores = [0.8, 0.8, 0.8, 0.8]
    mean, lo, hi = bootstrap_ci(scores)
    assert mean == pytest.approx(0.8)
    assert lo == pytest.approx(0.8)
    assert hi == pytest.approx(0.8)


def test_bootstrap_ci_empty():
    mean, lo, hi = bootstrap_ci([])
    assert mean == 0.0 and lo == 0.0 and hi == 0.0
