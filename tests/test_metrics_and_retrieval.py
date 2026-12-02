"""Pytest unit & integration tests — metrics, BM25/RRF/rerank, chunking, pipeline.

Run with:
    python -m pytest tests/ -v --tb=short
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

# Ensure project root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.generator import UPLOADED_DOC_SYSTEM_PROMPT, MockLLMGenerator
from src.ingestion import (
    Chunk,
    Document,
    FixedSizeChunker,
    ParentChildChunker,
    SemanticChunker,
    get_chunker,
    load_documents,
    load_uploaded_document,
)
from src.metrics import (
    abstention_accuracy,
    average_precision,
    bootstrap_ci,
    is_abstention,
    mrr,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    rouge_l,
    token_f1,
)
from src.retriever import (
    BM25Index,
    ChromaRetriever,
    RetrievalResult,
    expand_query,
    reciprocal_rank_fusion,
    rerank_candidates,
)


# =====================================================================
# Retrieval Metrics
# =====================================================================

class TestRecallAtK:

    def test_hit_at_first_position(self):
        assert recall_at_k(["a", "b", "c"], "a", k=3) == 1.0

    def test_hit_at_last_position(self):
        assert recall_at_k(["b", "c", "a"], "a", k=3) == 1.0

    def test_miss(self):
        assert recall_at_k(["b", "c", "d"], "a", k=3) == 0.0

    def test_k_truncation(self):
        assert recall_at_k(["b", "c", "a"], "a", k=2) == 0.0
        assert recall_at_k(["b", "c", "a"], "a", k=3) == 1.0

    def test_empty_list(self):
        assert recall_at_k([], "a", k=5) == 0.0


class TestPrecisionAndMAP:

    def test_precision_all_relevant(self):
        assert precision_at_k(["a", "a", "a"], "a", k=3) == 1.0

    def test_precision_partial(self):
        assert precision_at_k(["a", "b", "a"], "a", k=3) == pytest.approx(2 / 3)

    def test_precision_empty(self):
        assert precision_at_k([], "a", k=3) == 0.0

    def test_average_precision(self):
        assert average_precision(["a", "b", "a"], "a") == pytest.approx((1.0 + 2 / 3) / 2)
        assert average_precision(["b", "c"], "a") == 0.0


class TestMRR:

    def test_rank_1(self):
        assert mrr(["a", "b", "c"], "a") == 1.0

    def test_rank_2(self):
        assert mrr(["b", "a", "c"], "a") == 0.5

    def test_rank_3(self):
        assert mrr(["b", "c", "a"], "a") == pytest.approx(1 / 3)

    def test_not_found(self):
        assert mrr(["b", "c", "d"], "a") == 0.0

    def test_empty_list(self):
        assert mrr([], "a") == 0.0


class TestNDCGAtK:

    def test_perfect_ranking(self):
        assert ndcg_at_k(["a", "b", "c"], "a", k=3) == 1.0

    def test_suboptimal_ranking(self):
        score = ndcg_at_k(["b", "a", "c"], "a", k=3)
        assert 0.0 < score < 1.0

    def test_not_in_top_k(self):
        assert ndcg_at_k(["b", "c", "d"], "a", k=3) == 0.0

    def test_k_truncation(self):
        assert ndcg_at_k(["b", "c", "a"], "a", k=2) == 0.0
        assert ndcg_at_k(["b", "c", "a"], "a", k=3) > 0.0

    def test_exact_math(self):
        expected = (1.0 / math.log2(3)) / (1.0 / math.log2(2))
        assert ndcg_at_k(["b", "a", "c"], "a", k=3) == pytest.approx(expected)

    def test_duplicate_doc_ids_bounded(self):
        score = ndcg_at_k(["a", "a", "a"], "a", k=3)
        assert 0.0 <= score <= 1.0
        assert score == pytest.approx(1.0)


# =====================================================================
# Reference Generation Metrics & Statistics
# =====================================================================

class TestGenerationAndStats:

    def test_token_f1_exact_and_zero(self):
        assert token_f1("self attention mechanism", "self attention mechanism") == pytest.approx(1.0)
        assert token_f1("completely unrelated", "self attention") == 0.0

    def test_rouge_l(self):
        score = rouge_l("the cat sat on the mat", "the cat on the mat")
        assert 0.8 < score < 1.0
        assert rouge_l("", "hello") == 0.0

    def test_bootstrap_ci_deterministic(self):
        vals = [1.0, 0.8, 0.9, 0.7, 1.0]
        ci1 = bootstrap_ci(vals, n_boot=200, seed=42)
        ci2 = bootstrap_ci(vals, n_boot=200, seed=42)
        assert ci1 == ci2
        assert ci1[0] <= sum(vals) / len(vals) <= ci1[1]

    def test_percentile(self):
        assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50) == 30.0
        assert percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95) == pytest.approx(48.0)

    def test_abstention_metrics(self):
        assert is_abstention("I cannot answer based on the provided context.")
        assert not is_abstention("Self-attention computes softmax(Q K^T / sqrt(d_k)) V.")
        assert abstention_accuracy("I cannot answer based on the provided context.", True) == 1.0
        assert abstention_accuracy("Transformers use self-attention.", True) == 0.0
        assert abstention_accuracy("Transformers use self-attention.", False) == 1.0


# =====================================================================
# Chunking Strategies
# =====================================================================

class TestFixedSizeChunker:

    def _doc(self, n: int = 1000) -> Document:
        return Document(doc_id="test", text="x" * n, source="test.md")

    def test_chunk_count(self):
        chunks = FixedSizeChunker(chunk_size=500, chunk_overlap=0).chunk([self._doc()])
        assert len(chunks) == 2

    def test_overlap_increases_count(self):
        no_overlap = FixedSizeChunker(500, 0).chunk([self._doc()])
        with_overlap = FixedSizeChunker(500, 100).chunk([self._doc()])
        assert len(with_overlap) >= len(no_overlap)

    def test_determinism(self):
        doc = Document(doc_id="d", text="Hello world. Test doc.", source="d.md")
        c = FixedSizeChunker(10, 3)
        a, b = c.chunk([doc]), c.chunk([doc])
        assert len(a) == len(b)
        assert all(x.text == y.text and x.chunk_id == y.chunk_id for x, y in zip(a, b))

    def test_metadata_strategy(self):
        chunks = FixedSizeChunker(500, 0).chunk([self._doc(50)])
        assert chunks[0].metadata["strategy"] == "fixed"
        assert chunks[0].doc_id == "test"

    def test_overlap_ge_size_no_infinite_loop(self):
        chunks = FixedSizeChunker(chunk_size=10, chunk_overlap=15).chunk([self._doc(25)])
        assert len(chunks) > 0


class TestSemanticChunker:

    def _doc(self) -> Document:
        return Document(
            doc_id="s",
            text="One. Two. Three. Four. Five. Six. Seven.",
            source="s.md",
        )

    def test_produces_chunks(self):
        chunks = SemanticChunker(max_sentences=3, sentence_overlap=0).chunk([self._doc()])
        assert len(chunks) >= 2

    def test_determinism(self):
        c = SemanticChunker(2, 1)
        a, b = c.chunk([self._doc()]), c.chunk([self._doc()])
        assert len(a) == len(b)
        assert all(x.text == y.text for x, y in zip(a, b))

    def test_metadata_strategy(self):
        chunks = SemanticChunker(5, 1).chunk([self._doc()])
        assert chunks[0].metadata["strategy"] == "semantic"


class TestGetChunker:

    def test_fixed(self):
        assert isinstance(get_chunker({"strategy": "fixed"}), FixedSizeChunker)

    def test_semantic(self):
        assert isinstance(get_chunker({"strategy": "semantic"}), SemanticChunker)

    def test_parent_child(self):
        chunker = get_chunker({"strategy": "parent_child", "child_sentences": 2, "parent_sentences": 4})
        assert isinstance(chunker, ParentChildChunker)
        doc = Document(doc_id="pc", text="S1. S2. S3. S4. S5. S6.", source="pc.md")
        chunks = chunker.chunk([doc])
        assert len(chunks) >= 2
        assert "parent_text" in chunks[0].metadata
        assert len(chunks[0].metadata["parent_text"]) >= len(chunks[0].text)

    def test_unknown_raises(self):
        with pytest.raises(ValueError):
            get_chunker({"strategy": "banana"})


# =====================================================================
# BM25, Hybrid RRF & Stage-2 Reranker
# =====================================================================

class TestHybridRetrievalAndReranking:

    def test_bm25_exact_match(self):
        chunks = [
            Chunk("c1", "doc1", "Reciprocal Rank Fusion combines BM25 and dense search", 0),
            Chunk("c2", "doc2", "Transformers use sinusoidal positional encoding", 0),
        ]
        bm25 = BM25Index()
        bm25.index(chunks)
        hits = bm25.query("Reciprocal Rank Fusion BM25", top_k=2)
        assert hits[0].chunk_id == "c1"

    def test_reciprocal_rank_fusion_combines_lists(self):
        l1 = [
            RetrievalResult("c1", "d1", "text1", 0.9),
            RetrievalResult("c2", "d2", "text2", 0.8),
        ]
        l2 = [
            RetrievalResult("c2", "d2", "text2", 5.0),
            RetrievalResult("c3", "d3", "text3", 4.0),
        ]
        fused = reciprocal_rank_fusion([l1, l2], rrf_k=60, top_k=3)
        assert fused[0].chunk_id == "c2"  # ranked in both lists

    def test_rerank_promotes_query_coverage(self):
        cands = [
            RetrievalResult("c1", "d1", "unrelated filler words here", 0.9),
            RetrievalResult("c2", "d2", "HNSW multi layer graph approximate nearest neighbor", 0.85),
        ]
        reranked = rerank_candidates("HNSW approximate nearest neighbor", cands, top_k=2)
        assert reranked[0].chunk_id == "c2"

    def test_expand_query_generates_variants(self):
        variants = expand_query("What is the self-attention mechanism in transformers?")
        assert len(variants) >= 2
        assert variants[0].startswith("What is")

    def test_hybrid_retriever_end_to_end(self, tmp_path):
        chunks = [
            Chunk("c1", "doc1", "HNSW builds a multi-layer graph for fast ANN search", 0),
            Chunk("c2", "doc2", "Layer normalization stabilizes transformer training", 0),
        ]
        ret = ChromaRetriever(
            collection_name="test_hybrid",
            persist_dir=str(tmp_path / "db"),
            mode="hybrid",
            rerank=True,
        )
        ret.index_chunks(chunks)
        hits = ret.retrieve("HNSW graph ANN search", top_k=1)
        assert len(hits) == 1
        assert hits[0].doc_id == "doc1"
        ret.reset()


# =====================================================================
# Document loading & Eval Dataset
# =====================================================================

class TestDocumentLoading:

    def test_loads_sample_docs(self):
        docs_dir = str(Path(__file__).resolve().parent.parent / "data" / "docs")
        docs = load_documents(docs_dir)
        assert len(docs) >= 4
        ids = {d.doc_id for d in docs}
        assert {"transformer_architecture", "vector_databases", "rag_architectures", "llm_evaluation"} <= ids

    def test_load_uploaded_document_and_strict_grounding(self):
        doc = load_uploaded_document("custom_notes.md", b"# Custom\nApollo 11 landed in 1969.")
        assert doc.doc_id == "custom_notes"
        assert "Apollo 11" in doc.text

        with pytest.raises(ValueError):
            load_uploaded_document("bad.exe", b"binary")

        gen = MockLLMGenerator()
        miss = gen.generate(
            "What is the capital of Mars?",
            doc.text,
            system_prompt=UPLOADED_DOC_SYSTEM_PROMPT,
        )
        assert miss == "I cannot find the answer to this question in the uploaded document."


class TestEvalDataset:

    def test_structure(self):
        path = str(Path(__file__).resolve().parent.parent / "data" / "eval_dataset.json")
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        assert len(data) == 20
        for item in data:
            assert {"question_id", "question", "ground_truth_answer", "expected_doc_id", "difficulty"} <= set(item)


# =====================================================================
# Pipeline Integration (mock-llm, isolated temp dirs)
# =====================================================================

class TestPipelineIntegration:

    @pytest.mark.parametrize("cfg_name", ["fixed_chunk.yaml", "hybrid_rerank.yaml", "parent_child_hybrid.yaml"])
    def test_pipeline_mock_run(self, cfg_name, tmp_path):
        import yaml
        from src.pipeline import Pipeline

        config_path = str(Path(__file__).resolve().parent.parent / "configs" / cfg_name)
        with open(config_path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)

        cfg["data"]["persist_dir"] = str(tmp_path / "chroma")
        cfg["reports"]["output_dir"] = str(tmp_path / "reports")
        cfg["llm"]["provider"] = "mock"

        tmp_cfg = str(tmp_path / cfg_name)
        with open(tmp_cfg, "w", encoding="utf-8") as fh:
            yaml.dump(cfg, fh)

        pipeline = Pipeline(tmp_cfg, mock_llm=True)
        report = pipeline.run()

        assert "aggregate_metrics" in report
        assert "confidence_intervals" in report
        assert "latency_summary" in report
        assert "cost_summary" in report
        assert len(report["results"]) == 20
        assert 0.0 <= report["aggregate_metrics"]["mean_recall_at_k"] <= 1.0
        assert 0.0 <= report["aggregate_metrics"]["mean_precision_at_k"] <= 1.0
        assert 0.0 <= report["aggregate_metrics"]["mean_ndcg_at_k"] <= 1.0
        assert 0.0 <= report["aggregate_metrics"]["mean_abstention_accuracy"] <= 1.0


class TestFastAPIContract:

    def test_health_and_query(self):
        fastapi = pytest.importorskip("fastapi")
        from fastapi.testclient import TestClient
        import api

        client = TestClient(api.app)
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json() == {"status": "ok"}

        resp = client.post("/query", json={"question": "How does HNSW work?", "llm_provider": "mock"})
        assert resp.status_code == 200
        body = resp.json()
        assert "answer" in body and len(body["citations"]) > 0
