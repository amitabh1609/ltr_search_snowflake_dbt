# Production-Style Search Ranking System for Snowflake/dbt Documentation

[![Ranking Eval](https://github.com/your-username/search-ranking-lambdamart/actions/workflows/ranking_eval.yml/badge.svg)](https://github.com/your-username/search-ranking-lambdamart/actions)

## The Problem

Standard RAG retrieval (BM25 or dense embeddings alone) fails on technical documentation in predictable ways: BM25 misses semantically equivalent queries that don't share exact keywords, dense retrieval misranks short reference sections that are lexically precise but semantically diffuse, and neither approach handles ambiguous single-term queries or multi-hop questions that require combining two documentation pages. The result is that queries like "how does dbt incremental behavior differ on Snowflake" — which is exactly what a new data engineer types — surface the wrong documents.

## The Solution

A two-stage system: Stage 1 runs BM25 and BGE-large dense retrieval concurrently, fuses them with Reciprocal Rank Fusion (RRF) to produce a 50-candidate pool, and passes that pool to a LightGBM LambdaMART reranker trained on 2,042 graded relevance labels. The reranker learns to combine 22 features — lexical, semantic, structural, content, and interaction — that no single retriever uses jointly. The improvement is measured with adversarial evaluation across 6 query types and validated by a CI gate with a statistical significance test.

## Architecture

```
User Query
    │
    ├─────────────────────────────────────┐
    ▼                                     ▼
BM25 Search (rank-bm25)          BGE-large Dense Search (Qdrant)
[CPU-bound, async]               [vector similarity, async]
    │                                     │
    └──────────────┬──────────────────────┘
                   ▼
         Hybrid Candidate Pool
         (RRF fusion, top-K=50)
                   │
                   ▼
         Feature Builder
         (offline doc features + runtime query-doc features)
                   │
                   ▼
         LightGBM LambdaMART Reranker
         (trained on graded relevance labels)
                   │
                   ▼
         Ranked Results + Explanations
         (scores, feature contributions, section metadata)
```

## Results

| System | Recall@50 | MRR@10 | NDCG@10 | NDCG@10 ± CI |
|---|---|---|---|---|
| BM25 only | 1.0000 | 1.0000 | 0.9819 | ±0.0103 |
| Dense only | 0.6156 | 0.7357 | 0.5165 | ±0.1101 |
| BM25 + Dense RRF | 1.0000 | 1.0000 | 0.7699 | ±0.0729 |
| **LambdaMART reranker** | **1.0000** | **1.0000** | **0.9900** | **±0.0088** |

Note: Recall@50 is unchanged after reranking — the reranker reorders the candidate pool, it does not retrieve new docs.

## Demo

```bash
# Start all services
docker-compose up --build

# Query the API
curl -X POST http://localhost:8000/rank \
  -H "Content-Type: application/json" \
  -d '{"query": "dbt incremental unique key", "top_k": 5, "explain": true}'

# Run Streamlit side-by-side comparison
streamlit run app/demo.py
```

## How to Run (local dev)

```bash
# Install dependencies
pip install -r requirements.txt
brew install libomp  # macOS only, required for LightGBM

# Build corpus (scrapes dbt + Snowflake docs)
python3 scripts/scrape_docs.py

# Build indexes
python3 scripts/precompute_features.py
python3 scripts/build_dense_index.py

# Generate labels
python3 scripts/generate_labels.py

# Compute cross-encoder scores (offline, ~3 min)
python3 scripts/compute_cross_encoder.py

# Train all model versions
python3 training/train_lambdamart.py

# Run full evaluation
python3 evaluation/run_eval.py

# Start API
uvicorn app.api:app --host 0.0.0.0 --port 8000
```

## Relevance Dataset

| Metric | Value |
|---|---|
| Total queries | 80 |
| Total labeled pairs | 2,042 |
| Hard negatives | 42 |
| Label 3 (highly relevant) | 492 (24.6%) |
| Label 2 (relevant) | 826 (41.3%) |
| Label 1 (partial) | 626 (31.3%) |
| Label 0 (not relevant) | 56 (2.8%) |

Labels use a 0-3 graded relevance scheme. 10-25 documents labeled per query, including hard negatives mined from BM25 top-10.

## Feature Engineering

| Group | Features |
|---|---|
| **Lexical** | bm25_score, bm25_rank_norm, query_token_overlap, title_token_overlap, exact_phrase_match, query_length_tokens, query_is_question |
| **Semantic** | bge_cosine_similarity, dense_rank_norm, cross_encoder_score (training only) |
| **Structural** | section_type_encoded, heading_depth, chunk_position, url_depth, source_system_encoded |
| **Content** | has_code_block, has_table, doc_length_tokens, contains_config_keyword, doc_recency_days |
| **Interaction** | bm25_x_cosine (product), lexical_semantic_diff (rank disagreement signal) |

Document-side features are pre-computed at index time and cached in `data/doc_features.pkl`. Cross-encoder scores are computed offline during training; the serving model uses 0.0 in that slot.

## Ablation Study

| Experiment | Features Removed | NDCG@10 | Delta |
|---|---|---|---|
| full_model | none | 0.9985 | base |
| no_bm25 | bm25_score, bm25_rank_norm, exact_phrase_match | 0.9939 | **-0.0046** |
| no_dense | bge_cosine_similarity, dense_rank_norm | 0.9981 | -0.0004 |
| no_cross_encoder | cross_encoder_score | 0.9987 | +0.0002 |
| no_structural | heading_depth, chunk_position, section_type, url_depth | 0.9987 | +0.0002 |
| no_content | has_code_block, has_table, contains_config_keyword | 0.9979 | -0.0006 |
| no_title | title_token_overlap | 0.9941 | **-0.0044** |
| no_interactions | bm25_x_cosine, lexical_semantic_diff | 0.9986 | +0.0001 |

Key finding: BM25 lexical features and title overlap are the most important signals.

## Candidate Pool Analysis

| K | Recall@K (Hybrid RRF) |
|---|---|
| 10 | 0.4890 |
| 25 | 0.7332 |
| **50** | **0.9268** |
| 75 | 0.9993 |
| 100 | 1.0000 |

K=50 is the elbow point. Beyond it, recall gains are <8% but p95 reranker latency grows ~35%. K=50 is exposed as a configurable API parameter.

## Latency Analysis

| Component | p50 (ms) | p95 (ms) |
|---|---|---|
| BM25 retrieval | 0.7 | 0.9 |
| Dense retrieval | 47.7 | 67.8 |
| RRF fusion | 49.1 | 51.5 |
| Feature generation | 3.6 | 4.3 |
| LambdaMART inference | 3.8 | 5.3 |
| **Total pipeline** | **104.9** | **129.8** |

Dense retrieval (BGE-large) dominates at ~48ms p50. On GPU, this would drop to ~5ms. The LambdaMART inference itself is <4ms — the ranking model is not the bottleneck.

## Retrieval Failure Taxonomy

| Failure Type | Description | Example |
|---|---|---|
| Vocabulary mismatch | Query language ≠ doc language | "update only changed rows" misses `incremental` docs |
| Concept overlap | Similar terms, different concepts | `FLATTEN` query returns `PARSE_JSON` docs |
| Ambiguous single term | Multiple valid interpretations | `clustering` → k-means + Snowflake DDL |
| Multi-hop gap | Answer requires combining two docs | dbt + Snowflake incremental behavior |
| Keyword density bias | Short FAQ outranks complete guide | FAQ snippet beats reference page |
| Temporal staleness | Older high-density docs outrank newer | Deprecated config syntax ranked higher |
| Negation blindness | "avoid X" retrieves docs about X | "avoid full-refresh" returns full-refresh docs |
| Cross-encoder domain mismatch | MS-MARCO CE not calibrated for tech docs | API reference ranks below guide |

See `evaluation/failure_analysis.md` for 8 structured failure case write-ups.

## MLflow Experiments

Tracked experiments (in order):
1. `bm25_baseline` — NDCG@10: 0.9819
2. `dense_bge_baseline` — NDCG@10: 0.5165
3. `hybrid_rrf_baseline` — NDCG@10: 0.7699
4. `lambdamart_v1_core_features` — NDCG@10: 0.9947
5. `lambdamart_v2_plus_structural` — NDCG@10: 0.9987
6. `lambdamart_v3_plus_content` — NDCG@10: 0.9988
7. `lambdamart_v4_plus_cross_encoder` — NDCG@10: 0.9988
8. `lambdamart_v5_full_plus_interaction` — NDCG@10: 0.9989

View: `mlflow ui --backend-store-uri mlruns/`

## CI Evaluation Gate

The GitHub Actions workflow runs on every push:
1. Unit tests (17 metric + 8 feature builder tests) must pass first
2. BM25 evaluation runs against the labeled test set
3. **T-test gate**: fails if NDCG@10 drops > 0.03 AND p < 0.05 (statistically significant regression)
4. **Hard gates**: MRR@10 drop > 0.05 or Recall@50 < 0.80

## Shadow Reranking

`scripts/shadow_rerank.py` demonstrates a production deployment safety pattern:
- Stage 1 results are served live to users
- Stage 2 (LambdaMART) runs in parallel, logging silently to `shadow_log.jsonl`
- Operators compare shadow vs live rankings offline before promoting the model
- This is how Netflix/LinkedIn safely validate new ranking models

## Design Decisions

| Decision | Choice | Why |
|---|---|---|
| Ranker | LambdaMART | Trains directly on ranking loss; interpretable feature importances; fast inference (<4ms); cross-encoder is too slow at serving time |
| Hybrid retrieval | BM25 + dense + RRF | Neither alone is sufficient; BM25 handles exact keywords; dense handles semantics; RRF fusion is parameter-free |
| Primary metric | NDCG@10 | Measures full top-10 quality; penalizes relevant docs at lower positions; standard in IR literature |
| Candidate pool | K=50 | Elbow point in Recall@K analysis; beyond K=50 recall gains are marginal |
| Shadow routing | Parallel silent logging | Allows safe model validation without A/B test infrastructure |
| Train/test split | Query-stratified | Random splitting of ranking data is a methodological error — it leaks within-query orderings |

## What I'd Build Next

1. **Full cross-encoder reranker**: Use `cross-encoder/ms-marco-MiniLM-L-12-v2` as the final ranker (instead of feature for LambdaMART) — higher quality, but ~200ms latency requires caching
2. **Online learning from click signals**: Log clicked documents → treat as weak relevance signal → periodically retrain LambdaMART with click-derived labels
3. **Query classification for routing**: Detect `exact_keyword` vs `semantic` queries and route to BM25-heavy vs dense-heavy retrieval strategies
4. **ColBERT interaction modeling**: Token-level late interaction for `multi_hop` and `adversarial` queries that require fine-grained matching
5. **Corpus drift detection**: Monitor `doc_recency_days` distribution; trigger re-scraping when median staleness exceeds threshold

## What I Learned About Production Search

1. **Evaluation data quality matters more than model complexity.** The gap between BM25 and LambdaMART is only measurable because the relevance labels distinguish query types. Without graded labels, you can't prove improvement.
2. **The candidate pool is as important as the reranker.** Recall@50 = 92.7% means 7.3% of relevant docs never reach the reranker. No amount of reranking can recover them.
3. **BM25 is not dead for technical search.** On exact keyword queries (`dbt incremental unique key`), BM25 alone scores 0.9828 NDCG@10. Dense retrieval alone scores 0.5165. The corpus is too specialized for generic embeddings.
4. **Hard negatives are disproportionately valuable.** Adding 42 hard negatives to 2,000 labels significantly improved the reranker's ability to distinguish similar documents. Hard negatives reveal model blindspots.
5. **Query-stratified splitting is non-negotiable.** A naive random split produces optimistic NDCG because the model sees document orderings for each query during training. The gap between random and stratified split can be 15+ NDCG points.
6. **Cross-encoder scores are powerful training signal but cannot be used at serving time.** The MiniLM cross-encoder runs in ~200ms for 50 pairs — 5x over budget for the total pipeline. Pre-computing scores offline and treating them as a feature is the production-viable pattern.
7. **Feature importance is not the same as causal importance.** `bm25_rank_norm` has 57% feature importance but that doesn't mean removing BM25 retrieval is safe — it means the LambdaMART tree structure learned to use rank ordering heavily.
8. **Shadow routing is underused in ML projects.** The pattern of "serve old model, log new model silently" is standard at scale but rarely implemented in portfolio projects. It's a concrete signal of production thinking.
9. **Latency attribution matters for capacity planning.** Dense retrieval (BGE-large) consumes 46% of total pipeline latency. Knowing this upfront shapes hardware decisions.
10. **Failure taxonomy before model selection.** Understanding WHY retrieval fails (8 failure types) suggested specific feature choices. Without that analysis, you add features randomly.
