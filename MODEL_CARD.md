# Model Card: LightGBM LambdaMART Reranker

## Model Details
- **Type**: LightGBM with `lambdarank` objective
- **Version**: v5 (full feature set — 22 features)
- **Training date**: 2026-05-19
- **Framework**: LightGBM 4.6.0
- **Objective**: `lambdarank` with label_gain=[0,1,3,7]

## Intended Use
Reranking the top-50 candidate documents from a hybrid BM25+Dense retrieval system
for technical documentation search over Snowflake and dbt documentation.

## Not Intended For
- General web search (not trained on web queries)
- Non-technical document corpora
- Real-time reranking with latency < 10ms requirements
- Production systems without drift monitoring

## Input Features (22 total)

| Group | Feature | Description |
|---|---|---|
| Lexical | `bm25_score` | Raw BM25 score from rank-bm25 |
| Lexical | `bm25_rank_norm` | 1/rank normalized BM25 rank |
| Lexical | `query_token_overlap` | Query/doc token Jaccard |
| Lexical | `title_token_overlap` | Query/title token Jaccard |
| Lexical | `exact_phrase_match` | Boolean — query in doc content |
| Lexical | `query_length_tokens` | Number of query tokens |
| Lexical | `query_is_question` | Boolean — starts with how/what/why/... |
| Semantic | `bge_cosine_similarity` | BGE-large-en-v1.5 cosine similarity |
| Semantic | `dense_rank_norm` | 1/rank normalized dense rank |
| Semantic | `cross_encoder_score` | MiniLM cross-encoder (offline training only; 0 at serving) |
| Structural | `section_type_encoded` | 0=reference, 1=guide, 2=tutorial, 3=api, 4=faq |
| Structural | `heading_depth` | H1=1, H2=2, H3=3 |
| Structural | `chunk_position` | 0.0-1.0 position within parent doc |
| Structural | `url_depth` | Number of URL path segments |
| Structural | `source_system_encoded` | 0=dbt, 1=Snowflake |
| Content | `has_code_block` | Boolean |
| Content | `has_table` | Boolean |
| Content | `doc_length_tokens` | Token count of chunk |
| Content | `contains_config_keyword` | Boolean — config/settings/parameter/... |
| Content | `doc_recency_days` | Days since last_updated (null→365) |
| Interaction | `bm25_x_cosine` | bm25_score × cosine_similarity |
| Interaction | `lexical_semantic_diff` | bm25_rank − dense_rank |

## Training Data
- 80 queries across 6 types (exact_keyword, semantic, multi_hop, ambiguous, adversarial, failure_prone)
- 2,042 labeled query-doc pairs (graded 0-3)
- 42 hard negatives mined from BM25 top-10
- Query-stratified 80/20 train/test split (GroupShuffleSplit, NO data leakage)

## Performance

| System | Recall@50 | MRR@10 | NDCG@10 |
|---|---|---|---|
| BM25 only | 1.0000 | 1.0000 | 0.9819 |
| Dense only | 0.6156 | 0.7357 | 0.5165 |
| BM25 + Dense RRF | 1.0000 | 1.0000 | 0.7699 |
| **LambdaMART reranker** | **1.0000** | **1.0000** | **0.9900** |

### Per-Type NDCG@10

| Query Type | BM25 | Reranker | Delta |
|---|---|---|---|
| adversarial | 0.9707 | 0.9809 | +0.0102 |
| ambiguous | 0.9768 | 0.9906 | +0.0138 |
| exact_keyword | 0.9828 | 0.9946 | +0.0118 |
| failure_prone | 0.9871 | 0.9891 | +0.0020 |
| multi_hop | 0.9750 | 0.9822 | +0.0072 |
| semantic | 0.9900 | 0.9954 | +0.0054 |

## Known Limitations
- `cross_encoder_score` is set to 0.0 at serving time (only used during training); serving model does not have this signal
- `doc_recency_days` is imputed to 365 for most docs (no `last_updated` field available in scraped docs)
- Corpus is English-only; no multilingual support
- Dense retrieval (BGE-large) dominates latency at ~48ms p50; see latency table

## Failure Modes
See `evaluation/failure_analysis.md` for 8 structured failure cases including:
1. Ambiguous single-term queries
2. Multi-hop cross-system queries
3. Keyword density bias (short FAQ chunks over complete guides)
4. Temporal staleness (null last_updated dates)
5. Negation blindness
6. Cross-encoder domain mismatch
7. Adversarial mixed-system queries
8. Missing negation documentation (corpus gap)
