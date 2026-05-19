# Data Documentation

## Corpus (`corpus/`)

Scraped from Snowflake and dbt documentation. Each chunk is stored as a JSON file with the schema:

```json
{
    "doc_id": "unique identifier",
    "title": "document or section title",
    "content": "chunk text",
    "section_type": "reference|guide|tutorial|api|faq",
    "source_system": "dbt|snowflake",
    "heading_depth": 1,
    "chunk_position": 0.0,
    "url": "source URL",
    "url_depth": 3,
    "has_code_block": false,
    "has_table": false,
    "doc_length_tokens": 256,
    "last_updated": null,
    "parent_doc_id": "parent doc if applicable"
}
```

## Files

- `queries.csv` — 75-100 labeled queries with type annotations
- `relevance_labels.csv` — Graded relevance labels (0-3) for query-doc pairs
- `hard_negatives.csv` — Hard negative query-doc pairs from mining
- `doc_features.pkl` — Pre-computed document-side features (keyed by doc_id)
- `cross_encoder_scores.pkl` — Cross-encoder scores for training query-doc pairs

## Labeling Scheme

| Label | Meaning |
|-------|---------|
| 3 | Highly relevant — directly answers the query |
| 2 | Relevant — covers the topic well |
| 1 | Partially relevant — mentions topic but doesn't answer |
| 0 | Not relevant |
