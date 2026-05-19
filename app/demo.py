"""
Streamlit side-by-side comparison demo.
Shows BM25, Dense, and LambdaMART reranker results for any query.
Run with: streamlit run app/demo.py
"""

import sys
import csv
import json
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st

st.set_page_config(page_title="Search Ranking Demo", layout="wide")

DATA_DIR = Path(__file__).parent.parent / "data"
CORPUS_DIR = DATA_DIR / "corpus"


@st.cache_resource
def load_indexes():
    from retrieval.bm25 import BM25Index
    from retrieval.dense import DenseIndex
    from features.build_features import get_doc_features
    import lightgbm as lgb

    bm25 = BM25Index()
    bm25.build(CORPUS_DIR)

    dense = DenseIndex()
    dense.load_model()

    doc_features = get_doc_features()
    doc_map = {d["doc_id"]: d for d in bm25.get_all_docs()}

    model_path = Path(__file__).parent.parent / "models" / "lambdamart_best.txt"
    model = lgb.Booster(model_file=str(model_path))

    return bm25, dense, doc_features, doc_map, model


@st.cache_data
def load_queries():
    queries = []
    with open(DATA_DIR / "queries.csv") as f:
        for row in csv.DictReader(f):
            queries.append(row)
    return queries


@st.cache_data
def load_labels():
    labels = {}
    with open(DATA_DIR / "relevance_labels.csv") as f:
        for row in csv.DictReader(f):
            qid = row["query_id"]
            if qid not in labels:
                labels[qid] = {}
            labels[qid][row["doc_id"]] = int(row["label"])
    return labels


@st.cache_data
def load_metrics():
    path = DATA_DIR / "baseline_eval.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {}


def label_color(label):
    if label >= 3:
        return "🟢"
    elif label >= 2:
        return "🟡"
    elif label >= 1:
        return "🟠"
    else:
        return "🔴"


def render_result(rank, doc, score, stage_scores, label=None, show_features=False, feature_row=None):
    source_badge = "🏔️ Snowflake" if doc.get("source_system") == "snowflake" else "🔧 dbt"
    type_badge = doc.get("section_type", "")
    snippet = doc.get("content", "")[:150].strip() + "..."

    header = f"**#{rank}** {doc.get('title', '')[:70]}"
    if label is not None:
        header = f"{label_color(label)} {header}"

    with st.container():
        st.markdown(header)
        st.caption(f"{source_badge} · {type_badge} · Score: {score:.4f}")
        st.text(snippet)
        if stage_scores:
            cols = st.columns(3)
            cols[0].metric("BM25", f"{stage_scores.get('bm25_score', 0):.2f}")
            cols[1].metric("Cosine", f"{stage_scores.get('cosine_similarity', 0):.3f}")
            cols[2].metric("RRF", f"{stage_scores.get('rrf_score', 0):.4f}")
        if show_features and feature_row:
            with st.expander("Feature values"):
                st.json({k: round(float(v), 4) for k, v in feature_row.items()
                         if k != "doc_id" and isinstance(v, (int, float))})
        st.divider()


def run_search(query, bm25, dense, doc_features, doc_map, model, top_k=5):
    from retrieval.hybrid import reciprocal_rank_fusion
    from features.build_features import build_feature_row
    import numpy as np
    import pandas as pd

    bm25_results = bm25.search(query, top_k=50)
    dense_results = dense.search(query, top_k=50)
    fused = reciprocal_rank_fusion(bm25_results, dense_results, top_k=50)

    bm25_map = {r["doc_id"]: r for r in bm25_results}
    dense_map = {r["doc_id"]: r for r in dense_results}

    # Build features and rerank
    rows = []
    for cand in fused:
        doc_id = cand["doc_id"]
        doc = doc_map.get(doc_id, {"doc_id": doc_id, "title": "", "content": ""})
        bm25_r = bm25_map.get(doc_id, {"bm25_score": 0.0, "bm25_rank": 50})
        dense_r = dense_map.get(doc_id, {"cosine_similarity": 0.0, "dense_rank": 50})
        row = build_feature_row(query, doc, bm25_r["bm25_score"], bm25_r["bm25_rank"],
                                dense_r["cosine_similarity"], dense_r["dense_rank"],
                                None, doc_features)
        row["doc_id"] = doc_id
        rows.append(row)

    df = pd.DataFrame(rows)
    feat_cols = [c for c in model.feature_name() if c in df.columns]
    scores = model.predict(df[feat_cols].values.astype(np.float32))
    reranked_order = np.argsort(scores)[::-1]

    bm25_top = [
        (i + 1, doc_map.get(r["doc_id"], {}), r["bm25_score"], r, None)
        for i, r in enumerate(bm25_results[:top_k])
    ]
    dense_top = [
        (i + 1, doc_map.get(r["doc_id"], {}), r["cosine_similarity"], r, None)
        for i, r in enumerate(dense_results[:top_k])
    ]
    lm_top = [
        (new_rank + 1,
         doc_map.get(fused[i]["doc_id"], {}),
         float(scores[i]),
         {**bm25_map.get(fused[i]["doc_id"], {"bm25_score": 0.0}),
          **dense_map.get(fused[i]["doc_id"], {"cosine_similarity": 0.0}),
          "rrf_score": fused[i].get("rrf_score", 0.0)},
         rows[i])
        for new_rank, i in enumerate(reranked_order[:top_k])
    ]

    return bm25_top, dense_top, lm_top


# ── UI ────────────────────────────────────────────────────────────────────────

st.title("🔍 Search Ranking Demo: Snowflake + dbt Documentation")
st.caption("Two-stage BM25+Dense retrieval → LambdaMART reranker · Portfolio project")

bm25, dense, doc_features, doc_map, model = load_indexes()
queries_data = load_queries()
labels_data = load_labels()
metrics = load_metrics()

# Sidebar
with st.sidebar:
    st.header("Options")
    show_features = st.checkbox("Show feature values", value=False)
    show_labels = st.checkbox("Highlight relevance labels", value=True)
    top_k = st.slider("Results per column", 3, 10, 5)

    st.divider()
    st.header("Benchmark Queries")
    use_benchmark = st.checkbox("Use benchmark query", value=False)
    selected_qid = None
    if use_benchmark:
        q_options = {f"{q['query_id']}: {q['query_text'][:50]}": q for q in queries_data}
        selected_label = st.selectbox("Select query", list(q_options.keys()))
        selected_q = q_options[selected_label]
        selected_qid = selected_q["query_id"]
        default_query = selected_q["query_text"]
    else:
        default_query = "how to configure incremental models in dbt on Snowflake"

    st.divider()
    st.header("Current Eval Metrics")
    if metrics:
        st.metric("NDCG@10", f"{metrics.get('ndcg_at_10', 0):.4f}")
        st.metric("MRR@10", f"{metrics.get('mrr_at_10', 0):.4f}")
        st.metric("Recall@50", f"{metrics.get('recall_at_50', 0):.4f}")

query_input = st.text_input("Enter your query", value=default_query)
search_btn = st.button("🔍 Search", type="primary")

if search_btn and query_input.strip():
    with st.spinner("Retrieving and reranking..."):
        bm25_top, dense_top, lm_top = run_search(
            query_input.strip(), bm25, dense, doc_features, doc_map, model, top_k=top_k
        )

    doc_labels = labels_data.get(selected_qid, {}) if selected_qid and show_labels else {}

    cols = st.columns(3)
    with cols[0]:
        st.subheader("📄 BM25")
        for rank, doc, score, stage_scores, feature_row in bm25_top:
            label = doc_labels.get(doc.get("doc_id"), None)
            render_result(rank, doc, score, stage_scores, label if show_labels else None,
                          show_features, feature_row)

    with cols[1]:
        st.subheader("🧠 Dense (BGE-large)")
        for rank, doc, score, stage_scores, feature_row in dense_top:
            label = doc_labels.get(doc.get("doc_id"), None)
            render_result(rank, doc, score, stage_scores, label if show_labels else None,
                          show_features, feature_row)

    with cols[2]:
        st.subheader("🎯 LambdaMART Reranker")
        for rank, doc, score, stage_scores, feature_row in lm_top:
            label = doc_labels.get(doc.get("doc_id"), None)
            render_result(rank, doc, score, stage_scores, label if show_labels else None,
                          show_features, feature_row)

    if show_labels and doc_labels:
        st.info("Label legend: 🟢 Highly relevant (3) · 🟡 Relevant (2) · 🟠 Partial (1) · 🔴 Not relevant (0)")
