"""Streamlit dashboard for RAG evaluation comparison & live RAG playground.

Launch:
    python -m streamlit run app.py
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.generator import UPLOADED_DOC_SYSTEM_PROMPT, get_generator
from src.ingestion import get_chunker, load_documents, load_uploaded_document
from src.retriever import ChromaRetriever

# ── Page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Evaluation Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (dark-mode polish) ────────────────────────────────────
st.markdown(
    """
<style>
.metric-card {
    background: linear-gradient(135deg,#1e1e2e,#2d2d44);
    border: 1px solid #3d3d5c;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    margin: 6px 0;
}
.metric-value {font-size:1.85rem;font-weight:700;color:#58a6ff}
.metric-label {font-size:.85rem;color:#8b949e;margin-top:4px}
</style>
""",
    unsafe_allow_html=True,
)


# ── Helpers ──────────────────────────────────────────────────────────

def _load_reports(directory: str = "reports") -> List[Dict[str, Any]]:
    reports: List[Dict[str, Any]] = []
    rp = Path(directory)
    if not rp.exists():
        return reports
    for jf in sorted(rp.glob("*.json")):
        try:
            data = json.loads(jf.read_text(encoding="utf-8"))
            data["_filename"] = jf.name
            reports.append(data)
        except (json.JSONDecodeError, KeyError):
            continue
    return reports


def _card(label: str, value: float, delta: float | None = None) -> None:
    dh = ""
    if delta is not None:
        c = "#3fb950" if delta >= 0 else "#f85149"
        a = "↑" if delta >= 0 else "↓"
        dh = f'<div style="color:{c};font-size:.8rem">{a} {abs(delta):.4f}</div>'
    st.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-value">{value:.4f}</div>'
        f'<div class="metric-label">{label}</div>{dh}</div>',
        unsafe_allow_html=True,
    )


# ── Benchmark Tab ────────────────────────────────────────────────────

def _render_benchmark_tab(chosen: List[Dict[str, Any]]) -> None:
    st.header("📈 Aggregate Metrics")
    keys = [
        "mean_recall_at_k",
        "mean_precision_at_k",
        "mean_mrr",
        "mean_ndcg_at_k",
        "mean_faithfulness",
        "mean_token_f1",
        "mean_abstention_accuracy",
    ]
    nice = ["Recall@K", "Precision@K", "MRR", "NDCG@K", "Faithfulness", "Token F1", "Abstention"]
    cols = st.columns(len(keys))
    for col, k, n in zip(cols, keys, nice):
        with col:
            vals = [r.get("aggregate_metrics", {}).get(k, 0.0) for r in chosen]
            delta = vals[-1] - vals[0] if len(vals) > 1 else None
            _card(n, vals[-1], delta)

    # Side-by-side table
    st.header("📊 Side-by-Side Comparison")
    rows = []
    for r in chosen:
        agg = r.get("aggregate_metrics", {})
        ret = r.get("config", {}).get("retrieval", {})
        ch = r.get("config", {}).get("chunking", {})
        lsum = r.get("latency_summary", {})
        rows.append({
            "Experiment": r.get("experiment_name", "?"),
            "Strategy": ch.get("strategy", ""),
            "Mode": ret.get("mode", "dense"),
            "Rerank": ret.get("rerank", False),
            "Chunks": r.get("num_chunks", 0),
            "Recall@K": agg.get("mean_recall_at_k", 0.0),
            "Precision@K": agg.get("mean_precision_at_k", 0.0),
            "MRR": agg.get("mean_mrr", 0.0),
            "NDCG@K": agg.get("mean_ndcg_at_k", 0.0),
            "Faithfulness": agg.get("mean_faithfulness", 0.0),
            "Token F1": agg.get("mean_token_f1", 0.0),
            "Abstention": agg.get("mean_abstention_accuracy", 0.0),
            "Ret p95 (ms)": lsum.get("retrieval_p95_ms", 0.0),
        })
    st.dataframe(pd.DataFrame(rows), width="stretch")

    # Radar & Confidence Intervals
    st.header("🎯 Multi-Metric Radar & 95% Bootstrap CIs")
    rc1, rc2 = st.columns(2)

    with rc1:
        radar_fig = go.Figure()
        for r in chosen:
            agg = r.get("aggregate_metrics", {})
            r_vals = [agg.get(k, 0.0) for k in keys]
            radar_fig.add_trace(go.Scatterpolar(
                r=r_vals + [r_vals[0]],
                theta=nice + [nice[0]],
                fill="toself",
                name=r.get("experiment_name", "?"),
            ))
        radar_fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            template="plotly_dark",
            plot_bgcolor="#0d1117",
            paper_bgcolor="#0d1117",
            title="Architecture Profile (0–1)",
        )
        st.plotly_chart(radar_fig, width="stretch")

    with rc2:
        ci_rows = []
        for r in chosen:
            exp = r.get("experiment_name", "?")
            agg = r.get("aggregate_metrics", {})
            cis = r.get("confidence_intervals", {})
            for k, label in zip(
                ["mean_recall_at_k", "mean_precision_at_k", "mean_mrr", "mean_faithfulness", "mean_token_f1"],
                ["Recall@K", "Precision@K", "MRR", "Faithfulness", "Token F1"],
            ):
                val = agg.get(k, 0.0)
                lo, hi = cis.get(k, [val, val])
                ci_rows.append({
                    "Experiment": exp,
                    "Metric": label,
                    "Mean": val,
                    "err_plus": max(0.0, hi - val),
                    "err_minus": max(0.0, val - lo),
                })
        ci_df = pd.DataFrame(ci_rows)
        ci_fig = px.bar(
            ci_df,
            x="Metric",
            y="Mean",
            color="Experiment",
            barmode="group",
            error_y="err_plus",
            error_y_minus="err_minus",
            title="Metrics with 95% Bootstrap CIs",
            template="plotly_dark",
        )
        ci_fig.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117", yaxis_range=[0, 1.08])
        st.plotly_chart(ci_fig, width="stretch")

    # Latency charts
    st.header("⚡ Latency Percentiles & Recall@K")
    cdata: List[Dict[str, Any]] = []
    for r in chosen:
        exp = r.get("experiment_name", "?")
        for res in r.get("results", []):
            cdata.append({
                "Experiment": exp,
                "Difficulty": res.get("difficulty", "medium"),
                "Retrieval Latency (ms)": res.get("latency", {}).get("retrieval_ms", 0.0),
                "Generation Latency (ms)": res.get("latency", {}).get("generation_ms", 0.0),
                "Recall@K": res.get("metrics", {}).get("recall_at_k", 0.0),
                "Precision@K": res.get("metrics", {}).get("precision_at_k", 0.0),
                "Question": res.get("question", "")[:60],
            })
    if cdata:
        df = pd.DataFrame(cdata)
        c1, c2 = st.columns(2)
        with c1:
            fig = px.scatter(
                df,
                x="Retrieval Latency (ms)",
                y="Precision@K",
                color="Experiment",
                symbol="Difficulty",
                hover_data=["Question", "Recall@K"],
                title="Retrieval Latency vs Precision@K",
                template="plotly_dark",
            )
            fig.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117")
            st.plotly_chart(fig, width="stretch")
        with c2:
            lat_rows = []
            for r in chosen:
                lsum = r.get("latency_summary", {})
                exp = r.get("experiment_name", "?")
                lat_rows.append({"Experiment": exp, "Percentile": "Ret p50", "ms": lsum.get("retrieval_p50_ms", 0.0)})
                lat_rows.append({"Experiment": exp, "Percentile": "Ret p95", "ms": lsum.get("retrieval_p95_ms", 0.0)})
                lat_rows.append({"Experiment": exp, "Percentile": "Gen p95", "ms": lsum.get("generation_p95_ms", 0.0)})
            fig2 = px.bar(
                pd.DataFrame(lat_rows),
                x="Experiment",
                y="ms",
                color="Percentile",
                barmode="group",
                title="Stage Tail Latencies (p50 / p95 ms)",
                template="plotly_dark",
            )
            fig2.update_layout(plot_bgcolor="#0d1117", paper_bgcolor="#0d1117")
            st.plotly_chart(fig2, width="stretch")

    # Per-question drilldown
    st.header("🔍 Per-Question Analysis")
    fc1, fc2, fc3 = st.columns(3)
    with fc1:
        exp_pick = st.selectbox("Experiment", [r.get("experiment_name", "?") for r in chosen])
    with fc2:
        diff_filter = st.multiselect(
            "Difficulty",
            ["easy", "medium", "hard", "adversarial"],
            default=["easy", "medium", "hard", "adversarial"],
        )
    with fc3:
        threshold = st.slider("Precision@K ≤", 0.0, 1.0, 1.0, 0.1)

    target = next((r for r in chosen if r.get("experiment_name") == exp_pick), None)
    if target:
        results = target.get("results", [])
        filtered = [
            r for r in results
            if r.get("difficulty", "medium") in diff_filter
            and r["metrics"].get("precision_at_k", r["metrics"]["recall_at_k"]) <= threshold
        ]
        if not filtered:
            st.success("No queries match the current filter.")
        for r in filtered:
            m = r["metrics"]
            suspect = m.get("faithfulness", 1) < 0.5
            icon = "🔴" if suspect else "🟢"
            diff = r.get("difficulty", "medium")
            with st.expander(
                f"{icon} [{diff.upper()}] {r['question'][:75]}…  "
                f"[R@K {m['recall_at_k']:.2f} | P@K {m.get('precision_at_k', 0):.2f} | F1 {m.get('token_f1', 0):.2f}]"
            ):
                a, b = st.columns(2)
                with a:
                    st.markdown("**Question**")
                    st.write(r["question"])
                    st.markdown("**Expected doc**")
                    st.write(r["expected_doc_id"])
                    st.markdown("**Retrieved chunks**")
                    st.json(r.get("retrieved_chunks", []))
                with b:
                    st.markdown("**Generated answer**")
                    st.write(r["generated_answer"])
                    st.markdown("**Ground truth**")
                    st.write(r["ground_truth_answer"])
                mcols = st.columns(5)
                for mc, mk in zip(mcols, ["recall_at_k", "precision_at_k", "mrr", "faithfulness", "token_f1"]):
                    mc.metric(mk, f"{m.get(mk, 0.0):.4f}")
                if suspect:
                    st.error("⚠️ Potential hallucination — Faithfulness < 0.5")


# ── Live Playground Tab ──────────────────────────────────────────────

def _cleanup_uploaded_cache() -> None:
    """Release any cached uploaded-document retriever and temp directory."""
    old_ret = st.session_state.pop("uploaded_retriever", None)
    if old_ret is not None:
        try:
            old_ret.reset()
        except Exception:
            pass
    old_dir = st.session_state.pop("uploaded_persist_dir", None)
    if old_dir and os.path.isdir(old_dir):
        shutil.rmtree(old_dir, ignore_errors=True)
    st.session_state.pop("uploaded_cache_key", None)
    st.session_state.pop("uploaded_num_chunks", None)


def _render_playground_tab() -> None:
    st.header("🧪 Live RAG Playground")
    st.caption("Test chunking, retrieval modes (Dense / BM25 / Hybrid RRF), and Stage-2 reranking interactively.")

    uploaded_file = st.file_uploader(
        "Upload a custom document (optional — excludes default data/docs/)",
        type=["pdf", "txt", "md"],
        key="playground_uploader",
    )

    if uploaded_file is not None:
        st.info(
            f"📄 Querying **uploaded document only**: `{uploaded_file.name}` "
            f"({uploaded_file.size:,} bytes) — default `data/docs/` excluded."
        )
    else:
        _cleanup_uploaded_cache()
        st.info("📚 Querying **default knowledge base** (`data/docs/`).")

    pc1, pc2, pc3, pc4, pc5 = st.columns(5)
    with pc1:
        chunk_strategy = st.selectbox("Chunking", ["parent_child", "semantic", "fixed"])
    with pc2:
        mode = st.selectbox("Retrieval Mode", ["hybrid", "dense", "bm25"])
    with pc3:
        llm_provider = st.selectbox("LLM", ["mock", "gemini", "openai"])
    with pc4:
        rerank = st.checkbox("Stage-2 Rerank", value=True)
    with pc5:
        top_k = st.slider("Top-K", 1, 6, 3)

    query = st.text_input(
        "Ask a technical question about Transformers, Vector DBs, RAG, or LLM Eval:",
        value="How does Reciprocal Rank Fusion combine dense and BM25 search?",
    )

    if st.button("Run Query", type="primary") and query.strip():
        t0 = time.perf_counter()
        if uploaded_file is not None:
            cache_key = (uploaded_file.name, uploaded_file.size, chunk_strategy)
            if st.session_state.get("uploaded_cache_key") != cache_key:
                _cleanup_uploaded_cache()
                try:
                    doc = load_uploaded_document(uploaded_file.name, uploaded_file.getvalue())
                except Exception as exc:
                    st.error(f"Could not parse '{uploaded_file.name}': {exc}")
                    return
                chunks = get_chunker({"strategy": chunk_strategy}).chunk([doc])
                tmp_dir = tempfile.mkdtemp(prefix="rag_upload_")
                retriever = ChromaRetriever(
                    collection_name=f"uploaded_{uuid.uuid4().hex[:8]}",
                    persist_dir=tmp_dir,
                    mode=mode,
                    rerank=rerank,
                )
                retriever.index_chunks(chunks)
                st.session_state["uploaded_cache_key"] = cache_key
                st.session_state["uploaded_retriever"] = retriever
                st.session_state["uploaded_persist_dir"] = tmp_dir
                st.session_state["uploaded_num_chunks"] = len(chunks)

            retriever = st.session_state["uploaded_retriever"]
            retriever.mode = mode
            retriever.rerank = rerank
            num_chunks = st.session_state["uploaded_num_chunks"]
            hits = retriever.retrieve(query, top_k=top_k)
            system_prompt = UPLOADED_DOC_SYSTEM_PROMPT
        else:
            docs = load_documents("data/docs")
            chunks = get_chunker({"strategy": chunk_strategy}).chunk(docs)
            num_chunks = len(chunks)
            with tempfile.TemporaryDirectory() as tmp_dir:
                retriever = ChromaRetriever(
                    collection_name=f"playground_{chunk_strategy}_{mode}",
                    persist_dir=tmp_dir,
                    mode=mode,
                    rerank=rerank,
                )
                retriever.index_chunks(chunks)
                hits = retriever.retrieve(query, top_k=top_k)
                retriever.reset()
            system_prompt = None
        ret_ms = (time.perf_counter() - t0) * 1000

        context = "\n\n".join(h.metadata.get("parent_text") or h.text for h in hits)
        gen_cfg = {"provider": llm_provider}
        if llm_provider == "gemini":
            gen_cfg["model"] = "gemini-2.5-flash"
        elif llm_provider == "openai":
            gen_cfg["model"] = "gpt-4o-mini"
        try:
            generator = get_generator(gen_cfg)
            answer = generator.generate(query, context, system_prompt=system_prompt)
        except Exception as exc:
            st.error(f"Generation failed ({llm_provider}): {exc}")
            return

        st.success(f"Retrieved {len(hits)} chunks from {num_chunks} total chunks in {ret_ms:.1f} ms")
        st.subheader("Generated Answer (Grounded)")
        st.write(answer)

        st.subheader("Retrieved Context Chunks")
        for rank, h in enumerate(hits, start=1):
            with st.expander(f"Rank #{rank} — {h.doc_id} ({h.chunk_id}) | Score: {h.score:.4f}"):
                st.write(h.text)


# ── Main ─────────────────────────────────────────────────────────────

def main() -> None:
    st.title("📊 RAG Evaluation Dashboard")

    tab_bench, tab_play = st.tabs(["📊 Benchmark Comparison", "🧪 Live RAG Playground"])

    with tab_bench:
        reports = _load_reports()
        if not reports:
            st.warning(
                "No reports found in `reports/`. Run an evaluation first:\n\n"
                "```bash\npython run_eval.py --configs configs/fixed_chunk.yaml configs/semantic_chunk.yaml configs/hybrid_rerank.yaml --mock-llm\n```"
            )
        else:
            st.sidebar.header("📁 Report Selection")
            labels = [f"{r.get('experiment_name', '?')} — {r['_filename']}" for r in reports]
            sel = st.sidebar.multiselect(
                "Select reports to compare",
                range(len(reports)),
                default=list(range(min(4, len(reports)))),
                format_func=lambda i: labels[i],
            )
            if not sel:
                st.info("Select at least one report from the sidebar.")
            else:
                _render_benchmark_tab([reports[i] for i in sel])

    with tab_play:
        _render_playground_tab()

    st.markdown("---")
    st.markdown(
        '<div style="text-align:center;color:#8b949e">'
        "RAG Evaluation Pipeline · Hybrid RRF + Reranking · Bootstrap 95% CIs"
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
