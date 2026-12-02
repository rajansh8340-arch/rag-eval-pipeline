"""CLI entrypoint for the RAG Evaluation Pipeline.

Usage:
    python run_eval.py --config configs/fixed_chunk.yaml --mock-llm
    python run_eval.py --configs configs/fixed_chunk.yaml configs/semantic_chunk.yaml configs/hybrid_rerank.yaml --mock-llm
    python run_eval.py -c configs/hybrid_rerank.yaml --mock-llm --mode hybrid --top-k 5
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.pipeline import Pipeline


def _run_single(
    config_path: str,
    mock_llm: bool,
    top_k: int | None,
    mode: str | None,
) -> Dict[str, Any]:
    if not os.path.isfile(config_path):
        print(f"✗ Config not found: {config_path}")
        sys.exit(1)

    pipeline = Pipeline(config_path, mock_llm=mock_llm)
    if top_k is not None:
        pipeline.config["retrieval"]["top_k"] = top_k
    if mode is not None:
        pipeline.config["retrieval"]["mode"] = mode

    sep = "=" * 64
    print(sep)
    print("  RAG Evaluation Pipeline")
    print(sep)
    print(f"  Experiment : {pipeline.experiment_name}")
    print(f"  Config     : {config_path}")
    print(f"  Mode       : {pipeline.config['retrieval'].get('mode', 'dense')} "
          f"(rerank={pipeline.config['retrieval'].get('rerank', False)})")
    print(f"  Mock LLM   : {mock_llm}")
    print(f"  Top-K      : {pipeline.config['retrieval']['top_k']}")
    print(sep)

    report = pipeline.run()

    print(f"\n{sep}")
    print("  Results Summary")
    print(sep)
    cis = report.get("confidence_intervals", {})
    for k, v in report["aggregate_metrics"].items():
        ci_str = f"  95% CI {cis[k]}" if k in cis else ""
        print(f"  {k:.<30s} {v:.4f}{ci_str}")
    lat = report["stage_latencies"]
    lsum = report.get("latency_summary", {})
    print(f"  {'documents':.<30s} {report['num_documents']}")
    print(f"  {'chunks':.<30s} {report['num_chunks']}")
    print(f"  {'ingestion_ms':.<30s} {lat['ingestion_ms']:.1f}")
    print(f"  {'indexing_ms':.<30s} {lat['indexing_ms']:.1f}")
    print(f"  {'retrieval_p50 / p95 (ms)':.<30s} {lsum.get('retrieval_p50_ms', 0):.2f} / {lsum.get('retrieval_p95_ms', 0):.2f}")
    print(sep)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG Evaluation Pipeline — run configurable experiments.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("-c", "--config", help="Single YAML config path")
    group.add_argument(
        "--configs",
        nargs="+",
        help="Multiple YAML config paths to run and compare",
    )
    parser.add_argument("--mock-llm", action="store_true", help="Use zero-cost mock LLM")
    parser.add_argument("--top-k", type=int, default=None, help="Override retrieval top_k")
    parser.add_argument(
        "--mode",
        choices=["dense", "bm25", "hybrid"],
        default=None,
        help="Override retrieval mode",
    )
    args = parser.parse_args()

    configs: List[str] = [args.config] if args.config else args.configs
    reports = [_run_single(cfg, args.mock_llm, args.top_k, args.mode) for cfg in configs]

    if len(reports) > 1:
        print("\n" + "=" * 96)
        print("  Side-by-Side Benchmark Comparison")
        print("=" * 96)
        header = (
            f"{'Experiment':<20} {'R@K':>7} {'P@K':>7} {'MRR':>7} "
            f"{'NDCG':>7} {'Faith':>7} {'F1':>7} {'Abst':>7} {'p95(ms)':>9}"
        )
        print(header)
        print("-" * 96)
        for rep in reports:
            m = rep["aggregate_metrics"]
            p95 = rep.get("latency_summary", {}).get("retrieval_p95_ms", 0.0)
            print(
                f"{rep['experiment_name']:<20} "
                f"{m['mean_recall_at_k']:>7.4f} "
                f"{m['mean_precision_at_k']:>7.4f} "
                f"{m['mean_mrr']:>7.4f} "
                f"{m['mean_ndcg_at_k']:>7.4f} "
                f"{m['mean_faithfulness']:>7.4f} "
                f"{m['mean_token_f1']:>7.4f} "
                f"{m.get('mean_abstention_accuracy', 0.0):>7.4f} "
                f"{p95:>9.2f}"
            )
        print("=" * 96)


if __name__ == "__main__":
    main()
