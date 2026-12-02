"""End-to-end RAG evaluation pipeline orchestrator.

Reads a YAML config, ingests documents, indexes chunks into the retrieval
engine (Dense / BM25 / Hybrid RRF + Multi-Query + Stage-2 Reranking), runs
every eval question (including adversarial unanswerable queries) through
retrieval → generation → scoring, computes bootstrap confidence intervals,
latency percentiles, and token/cost estimates, and writes timestamped
JSON + CSV reports to ``reports/``.
"""

from __future__ import annotations

import csv
import json
import os
import random
import time
from datetime import datetime
from typing import Any, Dict, List

import numpy as np
import yaml

from src.generator import estimate_cost_usd, estimate_tokens, get_generator
from src.ingestion import get_chunker, load_documents
from src.metrics import (
    abstention_accuracy,
    average_precision,
    bootstrap_ci,
    is_abstention,
    mean_metric,
    mrr,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    rouge_l,
    token_f1,
)
from src.retriever import ChromaRetriever


class Pipeline:
    """Orchestrate ingestion → indexing → retrieval → generation → scoring."""

    def __init__(self, config_path: str, mock_llm: bool = False) -> None:
        with open(config_path, "r", encoding="utf-8") as fh:
            self.config: Dict[str, Any] = yaml.safe_load(fh)

        self.mock_llm = mock_llm
        self.seed: int = self.config.get("seed", 42)
        self._set_seeds()

        if mock_llm:
            self.config["llm"]["provider"] = "mock"

        self.experiment_name: str = self.config.get("experiment_name", "unnamed")

    def _set_seeds(self) -> None:
        random.seed(self.seed)
        np.random.seed(self.seed)

    def run(self) -> Dict[str, Any]:
        """Execute the full pipeline and return the report dict."""
        retrieval_cfg = self.config.get("retrieval", {})
        provider = self.config["llm"].get("provider", "mock")

        report: Dict[str, Any] = {
            "experiment_name": self.experiment_name,
            "timestamp": datetime.now().isoformat(),
            "config": self.config,
            "results": [],
            "aggregate_metrics": {},
            "confidence_intervals": {},
            "latency_summary": {},
            "cost_summary": {},
            "stage_latencies": {},
        }

        # 1 — Ingestion ------------------------------------------------
        t0 = time.perf_counter()
        docs = load_documents(self.config["data"]["docs_dir"])
        chunker = get_chunker(self.config["chunking"])
        chunks = chunker.chunk(docs)
        report["stage_latencies"]["ingestion_ms"] = round(
            (time.perf_counter() - t0) * 1000, 2
        )
        report["num_documents"] = len(docs)
        report["num_chunks"] = len(chunks)

        # 2 — Indexing --------------------------------------------------
        t0 = time.perf_counter()
        persist_dir = self.config["data"].get("persist_dir", "data/chromadb")
        retriever = ChromaRetriever(
            collection_name=retrieval_cfg.get("collection_name", "default"),
            persist_dir=persist_dir,
            embedding_model=self.config["embedding"]["model"],
            seed=self.seed,
            mode=retrieval_cfg.get("mode", "dense"),
            rrf_k=retrieval_cfg.get("rrf_k", 60),
            rerank=retrieval_cfg.get("rerank", False),
            candidate_k=retrieval_cfg.get("candidate_k", 10),
            query_transform=retrieval_cfg.get("query_transform", "none"),
        )
        retriever.index_chunks(chunks)
        report["stage_latencies"]["indexing_ms"] = round(
            (time.perf_counter() - t0) * 1000, 2
        )

        # 3 — Load eval dataset ----------------------------------------
        with open(self.config["data"]["eval_dataset"], "r", encoding="utf-8") as fh:
            eval_data: List[Dict[str, Any]] = json.load(fh)

        # 4 — Evaluate each question ------------------------------------
        generator = get_generator(self.config["llm"])
        top_k: int = retrieval_cfg.get("top_k", 3)

        all_recall: List[float] = []
        all_precision: List[float] = []
        all_mrr: List[float] = []
        all_ap: List[float] = []
        all_ndcg: List[float] = []
        all_faith: List[float] = []
        all_rel: List[float] = []
        all_f1: List[float] = []
        all_rouge: List[float] = []
        all_abstention: List[float] = []
        adv_hallucinations: List[float] = []
        ret_latencies: List[float] = []
        gen_latencies: List[float] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0

        for item in eval_data:
            question = item["question"]
            expected = item.get("expected_doc_id")
            is_unanswerable = expected is None
            gt_answer = item.get("ground_truth_answer", "")

            # retrieval
            t0 = time.perf_counter()
            hits = retriever.retrieve(question, top_k=top_k)
            retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)
            ret_latencies.append(retrieval_ms)

            retrieved_ids = [h.doc_id for h in hits]
            # Parent-child chunks supply parent_text in metadata
            context = "\n\n".join(h.metadata.get("parent_text") or h.text for h in hits)

            # generation
            t0 = time.perf_counter()
            answer = generator.generate(question, context)
            generation_ms = round((time.perf_counter() - t0) * 1000, 2)
            gen_latencies.append(generation_ms)

            p_tok = estimate_tokens(question + "\n" + context)
            c_tok = estimate_tokens(answer)
            total_prompt_tokens += p_tok
            total_completion_tokens += c_tok

            abst_acc = abstention_accuracy(answer, is_unanswerable)
            all_abstention.append(abst_acc)

            if is_unanswerable:
                adv_hallucinations.append(0.0 if is_abstention(answer) else 1.0)
                r = p = m = ap = n = 1.0 if is_abstention(answer) else 0.0
            else:
                r = recall_at_k(retrieved_ids, str(expected), top_k)
                p = precision_at_k(retrieved_ids, str(expected), top_k)
                m = mrr(retrieved_ids, str(expected))
                ap = average_precision(retrieved_ids, str(expected))
                n = ndcg_at_k(retrieved_ids, str(expected), top_k)
                all_recall.append(r)
                all_precision.append(p)
                all_mrr.append(m)
                all_ap.append(ap)
                all_ndcg.append(n)

            faith = generator.judge_faithfulness(question, answer, context)
            rel = generator.judge_relevancy(question, answer)
            f1 = token_f1(answer, gt_answer)
            rl = rouge_l(answer, gt_answer)

            all_faith.append(faith)
            all_rel.append(rel)
            all_f1.append(f1)
            all_rouge.append(rl)

            report["results"].append({
                "question_id": item.get("question_id", ""),
                "question": question,
                "difficulty": item.get("difficulty", "medium"),
                "expected_doc_id": expected,
                "is_unanswerable": is_unanswerable,
                "ground_truth_answer": gt_answer,
                "generated_answer": answer,
                "retrieved_doc_ids": retrieved_ids,
                "retrieved_chunks": [
                    {"chunk_id": h.chunk_id, "doc_id": h.doc_id, "score": h.score}
                    for h in hits
                ],
                "metrics": {
                    "recall_at_k": round(r, 4),
                    "precision_at_k": round(p, 4),
                    "mrr": round(m, 4),
                    "map": round(ap, 4),
                    "ndcg_at_k": round(n, 4),
                    "faithfulness": round(faith, 4),
                    "answer_relevancy": round(rel, 4),
                    "token_f1": round(f1, 4),
                    "rouge_l": round(rl, 4),
                    "abstention_accuracy": round(abst_acc, 4),
                },
                "latency": {
                    "retrieval_ms": retrieval_ms,
                    "generation_ms": generation_ms,
                },
            })

        # 5 — Aggregate metrics + Bootstrap 95% CIs + Latency & Cost ----
        report["aggregate_metrics"] = {
            "mean_recall_at_k": round(mean_metric(all_recall), 4),
            "mean_precision_at_k": round(mean_metric(all_precision), 4),
            "mean_mrr": round(mean_metric(all_mrr), 4),
            "mean_map": round(mean_metric(all_ap), 4),
            "mean_ndcg_at_k": round(mean_metric(all_ndcg), 4),
            "mean_faithfulness": round(mean_metric(all_faith), 4),
            "mean_answer_relevancy": round(mean_metric(all_rel), 4),
            "mean_token_f1": round(mean_metric(all_f1), 4),
            "mean_rouge_l": round(mean_metric(all_rouge), 4),
            "mean_abstention_accuracy": round(mean_metric(all_abstention), 4),
            "adversarial_hallucination_rate": round(mean_metric(adv_hallucinations), 4),
        }

        report["confidence_intervals"] = {
            "mean_recall_at_k": list(bootstrap_ci(all_recall, seed=self.seed)),
            "mean_precision_at_k": list(bootstrap_ci(all_precision, seed=self.seed)),
            "mean_mrr": list(bootstrap_ci(all_mrr, seed=self.seed)),
            "mean_ndcg_at_k": list(bootstrap_ci(all_ndcg, seed=self.seed)),
            "mean_faithfulness": list(bootstrap_ci(all_faith, seed=self.seed)),
            "mean_token_f1": list(bootstrap_ci(all_f1, seed=self.seed)),
        }

        report["latency_summary"] = {
            "retrieval_p50_ms": percentile(ret_latencies, 50),
            "retrieval_p95_ms": percentile(ret_latencies, 95),
            "generation_p50_ms": percentile(gen_latencies, 50),
            "generation_p95_ms": percentile(gen_latencies, 95),
        }

        total_cost = estimate_cost_usd(total_prompt_tokens, total_completion_tokens, provider)
        n_q = max(len(eval_data), 1)
        report["cost_summary"] = {
            "provider": provider,
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "estimated_total_cost_usd": round(total_cost, 6),
            "estimated_cost_per_1k_queries_usd": round((total_cost / n_q) * 1000.0, 4),
        }

        # 6 — Cleanup & save -------------------------------------------
        retriever.reset()
        self._save_report(report)
        return report

    def _save_report(self, report: Dict[str, Any]) -> None:
        output_dir = self.config["reports"].get("output_dir", "reports")
        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        json_path = os.path.join(output_dir, f"{self.experiment_name}_{ts}.json")
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=str)

        csv_path = os.path.join(output_dir, f"{self.experiment_name}_{ts}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow([
                "question_id", "difficulty", "question", "expected_doc_id",
                "recall_at_k", "precision_at_k", "mrr", "map", "ndcg_at_k",
                "faithfulness", "answer_relevancy", "token_f1", "rouge_l",
                "abstention_accuracy", "retrieval_ms", "generation_ms",
            ])
            for r in report["results"]:
                writer.writerow([
                    r["question_id"], r["difficulty"], r["question"], r["expected_doc_id"],
                    r["metrics"]["recall_at_k"], r["metrics"]["precision_at_k"],
                    r["metrics"]["mrr"], r["metrics"]["map"], r["metrics"]["ndcg_at_k"],
                    r["metrics"]["faithfulness"], r["metrics"]["answer_relevancy"],
                    r["metrics"]["token_f1"], r["metrics"]["rouge_l"],
                    r["metrics"]["abstention_accuracy"],
                    r["latency"]["retrieval_ms"], r["latency"]["generation_ms"],
                ])

        print(f"  ✓ JSON report → {json_path}")
        print(f"  ✓ CSV  report → {csv_path}")
