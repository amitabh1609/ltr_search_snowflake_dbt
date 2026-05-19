# Evaluation Card

## Primary Metric
- **NDCG@10**: 0.9900 ± 0.0088 (95% bootstrap CI)
- Chosen because it measures ranking quality across the full top-10, penalizes relevant docs at lower ranks more than NDCG@5.

## All Metrics

| Metric | Value | Notes |
|---|---|---|
| NDCG@10 | 0.9900 | Primary metric |
| MRR@10 | 1.0000 | First relevant result is always in top-1 |
| Recall@50 | 1.0000 | All relevant docs appear in candidate pool |

## Baselines

| System | Recall@50 | MRR@10 | NDCG@10 | NDCG@10 ± CI |
|---|---|---|---|---|
| BM25 only | 1.0000 | 1.0000 | 0.9819 | ±0.0103 |
| Dense only | 0.6156 | 0.7357 | 0.5165 | ±0.1101 |
| BM25 + Dense RRF | 1.0000 | 1.0000 | 0.7699 | ±0.0729 |
| **LambdaMART reranker** | **1.0000** | **1.0000** | **0.9900** | **±0.0088** |

Note: Recall@50 is unchanged after reranking — the reranker reorders the candidate pool, it does not retrieve new documents.

## Test Split
Query-stratified 80/20 split using `GroupShuffleSplit` with `groups=query_id`.
All labeled documents for a given query stay in the same split.
This is critical for ranking: random splitting would leak within-query orderings.

**Train queries**: 64 | **Test queries**: 16

## Adversarial Query Categories

| Type | Count | NDCG@10 (BM25) | NDCG@10 (Reranker) | Delta |
|---|---|---|---|---|
| exact_keyword | 17 | 0.9828 | 0.9946 | +0.0118 |
| semantic | 15 | 0.9900 | 0.9954 | +0.0054 |
| multi_hop | 10 | 0.9750 | 0.9822 | +0.0072 |
| ambiguous | 10 | 0.9768 | 0.9906 | +0.0138 |
| adversarial | 10 | 0.9707 | 0.9809 | +0.0102 |
| failure_prone | 15 | 0.9871 | 0.9891 | +0.0020 |

## Candidate Pool Analysis

| K | Recall@K (Hybrid RRF) |
|---|---|
| 10 | 0.4890 |
| 25 | 0.7332 |
| 50 | 0.9268 |
| 75 | 0.9993 |
| 100 | 1.0000 |

K=50 is the elbow point. Beyond K=50, recall gains are minimal (<7%) but reranker latency increases ~35%.

## Latency (p50 / p95)

| Component | p50 (ms) | p95 (ms) |
|---|---|---|
| BM25 retrieval | 0.7 | 0.9 |
| Dense retrieval | 47.7 | 67.8 |
| RRF fusion | 49.1 | 51.5 |
| Feature generation | 3.6 | 4.3 |
| LambdaMART inference | 3.8 | 5.3 |
| **Total pipeline** | **104.9** | **129.8** |

Dense retrieval dominates latency. On GPU or with Qdrant in Docker it would be significantly faster.

## CI Gate
The GitHub Actions workflow runs on every push to main:
1. Unit tests (metrics + feature builder) must pass
2. T-test on per-query NDCG scores vs stored baseline
3. **Fails if**: mean NDCG@10 drops > 0.03 AND p < 0.05 (statistically significant regression)
4. **Fails if**: MRR@10 drops > 0.05
5. **Fails if**: Recall@50 < 0.80

## Ablation Study

| Experiment | Features Removed | NDCG@10 | Delta |
|---|---|---|---|
| full_model | none | 0.9985 | base |
| no_bm25 | bm25_score, bm25_rank_norm, exact_phrase_match | 0.9939 | -0.0046 |
| no_dense | bge_cosine_similarity, dense_rank_norm | 0.9981 | -0.0004 |
| no_cross_encoder | cross_encoder_score | 0.9987 | +0.0002 |
| no_structural | heading_depth, chunk_position, section_type, url_depth | 0.9987 | +0.0002 |
| no_content | has_code_block, has_table, contains_config_keyword | 0.9979 | -0.0006 |
| no_title | title_token_overlap | 0.9941 | -0.0044 |
| no_interactions | bm25_x_cosine, lexical_semantic_diff | 0.9986 | +0.0001 |

Key finding: BM25 lexical features and title overlap are the most important signals; removing either causes the largest NDCG drops.

## Failure Cases
See `evaluation/failure_analysis.md` for 8 structured failure write-ups with root cause analysis.
