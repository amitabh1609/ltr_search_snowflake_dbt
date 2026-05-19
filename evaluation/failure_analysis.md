# Retrieval Failure Taxonomy

## Failure Type Table

| Failure Type | Description | Example Query | Root Cause |
|---|---|---|---|
| **Vocabulary mismatch** | Query uses natural language; relevant docs use technical jargon | "how to update only changed rows" → misses `incremental` docs | BM25 lexical gap; dense retrieval partially recovers |
| **Concept overlap** | Two docs cover similar terms but different concepts | Query: `FLATTEN syntax` → returns `PARSE_JSON` docs | Both involve JSON; BM25 can't distinguish intent |
| **Ambiguous single term** | One-word queries have multiple valid interpretations | `clustering` → returns k-means content, not Snowflake DDL | No context to disambiguate; dense similarity diffuses across meanings |
| **Multi-hop gap** | Correct answer requires combining two separate pages | `dbt incremental behavior on Snowflake` → no single doc covers both systems | Corpus chunking splits cross-system information across documents |
| **Keyword density bias** | Shorter docs with high keyword density outrank longer, more complete answers | FAQ entry outranks detailed guide | BM25 doesn't normalize by document depth/completeness |
| **Temporal staleness** | Older docs with higher keyword frequency outrank newer accurate docs | Deprecated config syntax ranked above current syntax | `doc_recency_days` feature helps but corpus `last_updated` is often null |
| **Negation blindness** | "How to avoid X" retrieves docs about X | "avoid full-refresh in dbt" → returns full-refresh docs | Neither BM25 nor cosine handles logical negation |
| **Cross-encoder calibration gap** | Cross-encoder score trained on MS-MARCO (web search) may not transfer to technical docs | API reference ranks below guide for exact function query | Domain mismatch in cross-encoder training data |

---

## Structured Failure Cases

### Case 1: Ambiguous "clustering"
- **Query**: `clustering`
- **Expected**: Snowflake clustering key documentation
- **Observed**: Mix of Snowflake cluster key docs + dbt clustering + unrelated ML references
- **Root cause**: Single-token query with no context; dense similarity spreads across all clustering meanings
- **Metric impact**: NDCG@10 for `ambiguous` type = 0.9906 (second-lowest type)
- **Potential fix**: Query classification layer that routes single-term ambiguous queries to BM25-only retrieval with source filter

### Case 2: Multi-hop incremental + Snowflake strategy
- **Query**: `how does dbt incremental strategy behave differently on Snowflake`
- **Expected**: Doc covering `merge_update_columns` or Snowflake-specific incremental configs
- **Observed**: General dbt incremental docs rank high; Snowflake-specific adapter config pages rank lower
- **Root cause**: The answer lives at the intersection of two documentation trees, not in any single chunk; RRF fusion improves but doesn't fully solve this
- **Metric impact**: Multi-hop NDCG@10 = 0.9822 vs 0.9954 for semantic queries
- **Potential fix**: ColBERT-style late interaction or a dedicated cross-doc synthesis step

### Case 3: Failure-prone "slow after materialization change"
- **Query**: `why is my dbt model slow after materialization change`
- **Expected**: Performance troubleshooting sections about view → table transition costs
- **Observed**: General materialization docs returned; performance docs require query terms not in this query
- **Root cause**: The query describes a symptom, not the technical term; BM25 keyword match fails; dense partially recovers via semantic similarity
- **Metric impact**: failure_prone NDCG@10 = 0.9891 (lowest type)
- **Potential fix**: Query expansion with technical synonyms; separate troubleshooting corpus

### Case 4: Hard negative — PARSE_JSON vs FLATTEN
- **Query**: `FLATTEN function syntax`
- **Hard negative**: `JSON_EXTRACT_PATH_TEXT` docs
- **Why confusing**: Both handle JSON in Snowflake; BM25 matches "JSON", "syntax", "function"; cosine similarity is high due to semantic overlap
- **Model behavior**: LambdaMART correctly demotes JSON_EXTRACT via `title_token_overlap` (FLATTEN not in title) and `exact_phrase_match`
- **Lesson**: Hard negatives for syntactically similar but semantically distinct functions are critical training signal

### Case 5: Keyword density bias
- **Query**: `dbt incremental model unique key configuration`
- **Expected**: The dedicated `unique_key` reference page
- **Observed**: Shorter FAQ chunks about unique keys rank highly due to high term density relative to length
- **Root cause**: BM25 favors shorter high-density documents; `doc_length_tokens` feature in LambdaMART helps penalize this
- **Potential fix**: Add a `chunk_completeness` feature: cross-encoder score normalized by chunk length

### Case 6: Temporal staleness
- **Query**: `dbt snapshot strategy timestamp vs check`
- **Observed**: Some older snapshot docs with deprecated syntax (`invalidate_hard_deletes` config) ranked above current docs
- **Root cause**: Most corpus docs have `last_updated=null` → imputed to 365 days; real staleness can't be measured
- **Potential fix**: Periodic re-scraping with `last_modified` headers; use `doc_recency_days` as hard filter, not soft feature

### Case 7: Adversarial mixed-system query
- **Query**: `Snowflake warehouse cost optimization dbt incremental`
- **Expected**: A balanced set of cost docs + incremental strategy docs
- **Observed**: Pure Snowflake cost docs dominate; dbt incremental docs underrepresented
- **Root cause**: "cost optimization" has stronger Snowflake-only signal; `source_system_encoded` feature creates implicit bias
- **Potential fix**: Explicit query routing: detect multi-system queries and enforce balanced candidate pool (25 dbt + 25 Snowflake)

### Case 8: Negation blindness
- **Query**: `why does my dbt seed overwrite production data`
- **Expected**: Safety/protection documentation; `--full-refresh` flag explanation
- **Observed**: General seed documentation returned; no doc explicitly addresses "accidental overwrite"
- **Root cause**: No doc in corpus says "do not overwrite production"; the negative case isn't documented
- **Lesson**: Failure taxonomy item: **missing negation docs** in the corpus. This is a data gap, not a model failure.
