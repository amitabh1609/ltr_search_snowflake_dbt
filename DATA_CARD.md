# Data Card: Snowflake + dbt Documentation Corpus

## Sources
- **dbt documentation** (docs.getdbt.com) — scraped May 2026
- **Snowflake documentation** (docs.snowflake.com) — scraped May 2026

Focus areas: incremental models, materializations, sources, seeds, snapshots, exposures,
tests, Snowflake adapter configs, warehouse sizing, clustering, query optimization,
VARIANT/FLATTEN/PARSE_JSON, performance, resource monitors.

## Corpus Statistics
- **Total chunks**: 704
- **dbt chunks**: 294 (41.8%)
- **Snowflake chunks**: 410 (58.2%)
- **Chunk size**: ~512 tokens (char-based splitting with section boundary awareness)
- **Chunk overlap**: ~64 tokens
- **Average chunk length**: ~89 tokens (many short section headers; longer technical sections up to ~500 tokens)

## Section Type Distribution
| Section Type | Count | % |
|---|---|---|
| reference | ~210 | ~30% |
| guide | ~350 | ~50% |
| tutorial | ~35 | ~5% |
| api | ~70 | ~10% |
| faq | ~39 | ~5% |

## Query Set
- **Total queries**: 80
- **Query type distribution**:

| Type | Count | Description |
|---|---|---|
| exact_keyword | 17 | Config names, SQL syntax, function names |
| semantic | 15 | Natural language, no exact match |
| multi_hop | 10 | Requires combining two concepts |
| ambiguous | 10 | Multiple valid interpretations |
| adversarial | 10 | Mixed concepts, hard to rank |
| failure_prone | 15 | Real-world troubleshooting |

## Labeling Scheme
Graded relevance labels (0-3):

| Label | Meaning | Count | % |
|---|---|---|---|
| 0 | Not relevant | 56 | 2.8% |
| 1 | Partially relevant | 626 | 31.3% |
| 2 | Relevant | 826 | 41.3% |
| 3 | Highly relevant | 492 | 24.6% |

Total: 2,000 labeled query-doc pairs.

## Hard Negatives
- **Count**: 42 pairs
- **Mining method**: Top-10 BM25 results with label 0 or 1 (high BM25 rank but low relevance)
- **Examples**:
  - Query: `FLATTEN function syntax` → Hard negative: `JSON_EXTRACT_PATH_TEXT` docs
  - Query: `dbt incremental unique key` → Hard negative: `dbt primary key test` docs
  - Query: `Snowflake warehouse auto-suspend` → Hard negative: `resource monitor threshold` docs

## Difficult Query Examples
1. `clustering` — ambiguous between Snowflake DDL and ML terminology
2. `how does dbt incremental strategy behave differently on Snowflake` — requires cross-system knowledge
3. `dbt snapshot not capturing deletes` — troubleshooting; answer implicit in snapshot strategy docs
4. `Snowflake warehouse cost optimization dbt incremental` — adversarial mixed-system query
5. `why is my dbt model slow after materialization change` — symptom-based query; technical term not in query

## Limitations
- Labels generated heuristically (BM25 score + term overlap) and not manually reviewed
- `last_updated` field is null for most documents; recency signal is limited
- Some source URLs returned 404 (7 of 47 URLs scraped), reducing coverage
- Corpus covers public documentation only; private configurations not represented
