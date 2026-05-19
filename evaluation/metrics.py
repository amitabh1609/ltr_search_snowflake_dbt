"""
Core ranking metrics implemented from scratch.
All functions have unit tests in tests/test_metrics.py.
"""

import math
import random
from typing import List, Tuple


def dcg_at_k(relevance_scores: List[int], k: int) -> float:
    """Discounted Cumulative Gain at K using log base 2."""
    dcg = 0.0
    for i, rel in enumerate(relevance_scores[:k], start=1):
        dcg += (2 ** rel - 1) / math.log2(i + 1)
    return dcg


def ndcg_at_k(relevance_scores: List[int], k: int) -> float:
    """
    Normalized DCG@K.
    relevance_scores: ordered list of graded labels for retrieved docs.
    Returns 0.0 if there are no relevant docs.
    """
    idcg = dcg_at_k(sorted(relevance_scores, reverse=True), k)
    if idcg == 0.0:
        return 0.0
    return dcg_at_k(relevance_scores, k) / idcg


def mrr_at_k(relevance_scores: List[int], k: int, threshold: int = 2) -> float:
    """
    Mean Reciprocal Rank — position of first doc with label >= threshold.
    Returns 0.0 if no relevant doc found in top-K.
    """
    for i, rel in enumerate(relevance_scores[:k], start=1):
        if rel >= threshold:
            return 1.0 / i
    return 0.0


def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """
    Fraction of relevant docs found in top-K retrieved.
    Returns 0.0 if no relevant docs exist.
    """
    if not relevant_ids:
        return 0.0
    retrieved_set = set(retrieved_ids[:k])
    relevant_set = set(relevant_ids)
    return len(retrieved_set & relevant_set) / len(relevant_set)


def bootstrap_ci(
    scores: List[float],
    n_iterations: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """
    Bootstrap confidence interval on per-query metric scores.
    Returns: (mean, lower_bound, upper_bound)
    """
    rng = random.Random(seed)
    n = len(scores)
    if n == 0:
        return 0.0, 0.0, 0.0

    means = []
    for _ in range(n_iterations):
        sample = [rng.choice(scores) for _ in range(n)]
        means.append(sum(sample) / n)

    means.sort()
    alpha = (1.0 - ci) / 2
    lo = means[int(alpha * n_iterations)]
    hi = means[int((1 - alpha) * n_iterations)]
    return sum(scores) / n, lo, hi
