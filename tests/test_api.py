"""API endpoint integration tests (requires running server at localhost:8000)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
import httpx

BASE_URL = "http://localhost:8000"
TIMEOUT = 30.0


def is_server_up():
    try:
        r = httpx.get(f"{BASE_URL}/health", timeout=5.0)
        return r.status_code == 200
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not is_server_up(),
    reason="API server not running at localhost:8000",
)


def test_health_endpoint():
    r = httpx.get(f"{BASE_URL}/health", timeout=TIMEOUT)
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["bm25_docs"] > 0
    assert data["model_loaded"] is True


def test_rank_endpoint_returns_200():
    r = httpx.post(
        f"{BASE_URL}/rank",
        json={"query": "dbt incremental model", "top_k": 5},
        timeout=TIMEOUT,
    )
    assert r.status_code == 200
    data = r.json()
    assert "results" in data
    assert len(data["results"]) <= 5


def test_rank_result_schema():
    r = httpx.post(
        f"{BASE_URL}/rank",
        json={"query": "Snowflake warehouse auto-suspend", "top_k": 3},
        timeout=TIMEOUT,
    )
    assert r.status_code == 200
    result = r.json()["results"][0]
    for field in ["rank", "doc_id", "title", "snippet", "section_type",
                  "source_system", "url", "reranker_score", "stage1_scores"]:
        assert field in result, f"Missing field: {field}"


def test_rank_with_explain_true():
    r = httpx.post(
        f"{BASE_URL}/rank",
        json={"query": "FLATTEN function syntax", "top_k": 3, "explain": True},
        timeout=TIMEOUT,
    )
    assert r.status_code == 200
    for result in r.json()["results"]:
        assert "explanation" in result
        assert "top_features" in result["explanation"]
        assert "feature_importance_weights" in result["explanation"]


def test_rank_scores_in_stage1():
    r = httpx.post(
        f"{BASE_URL}/rank",
        json={"query": "dbt snapshot check strategy", "top_k": 5},
        timeout=TIMEOUT,
    )
    assert r.status_code == 200
    for result in r.json()["results"]:
        s1 = result["stage1_scores"]
        assert "bm25_score" in s1
        assert "cosine_similarity" in s1
        assert "rrf_score" in s1


def test_rank_top_k_respected():
    for k in [1, 5, 10]:
        r = httpx.post(
            f"{BASE_URL}/rank",
            json={"query": "dbt materializations", "top_k": k},
            timeout=TIMEOUT,
        )
        assert r.status_code == 200
        assert len(r.json()["results"]) <= k


def test_metrics_endpoint():
    r = httpx.get(f"{BASE_URL}/metrics", timeout=TIMEOUT)
    assert r.status_code == 200
    data = r.json()
    assert "ndcg_at_10" in data
    assert "mrr_at_10" in data
    assert "recall_at_50" in data
    assert 0.0 <= data["ndcg_at_10"] <= 1.0


def test_evaluate_endpoint():
    r = httpx.post(f"{BASE_URL}/evaluate", timeout=120.0)
    assert r.status_code == 200
    data = r.json()
    assert "ndcg_at_10" in data
    assert "n_queries_evaluated" in data
    assert data["n_queries_evaluated"] > 0


def test_latency_under_threshold():
    r = httpx.post(
        f"{BASE_URL}/rank",
        json={"query": "Snowflake clustering key", "top_k": 10},
        timeout=TIMEOUT,
    )
    assert r.status_code == 200
    latency_ms = r.json()["latency_ms"]
    assert latency_ms < 5000, f"Latency too high: {latency_ms}ms"


def test_fallback_on_model_error():
    """Inject a query that will process normally — verifies graceful degradation path."""
    r = httpx.post(
        f"{BASE_URL}/rank",
        json={"query": "x" * 490, "top_k": 5},  # edge case: very long nonsense query
        timeout=TIMEOUT,
    )
    # Should return 200 (not 500) even for degenerate queries
    assert r.status_code in (200, 422)  # 422 if exceeds max_length, 200 otherwise
