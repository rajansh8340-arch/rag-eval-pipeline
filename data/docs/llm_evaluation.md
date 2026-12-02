# LLM & RAG Evaluation Methodologies

Evaluating Retrieval-Augmented Generation (RAG) systems requires decomposing performance into **retrieval quality** and **generation quality**. Without separate diagnostics, it is impossible to tell whether a bad answer came from missing context (retriever failure) or hallucination despite good context (generator failure).

## Retrieval Metrics

**Recall@K** measures whether at least one relevant document appears in the top-K retrieved results. It is a binary per-query metric useful for measuring coverage.

**Precision@K** measures the fraction of retrieved top-K chunks that belong to relevant documents, penalizing noisy retrievers that return irrelevant distractors.

**Mean Reciprocal Rank (MRR)** equals 1 / rank of the first relevant result. MRR is ideal when users care about finding the right source at the very top of the ranked list.

**Normalized Discounted Cumulative Gain (NDCG@K)** applies logarithmic position discounting (1 / log2(i + 1)) to reward placing relevant documents higher in the top-K ranking.

**Mean Average Precision (MAP)** averages precision values at every rank where a relevant item is retrieved, summarizing the full precision-recall curve.

## Generation Metrics

**Faithfulness** (groundedness) measures whether every factual claim in the generated answer is supported by the retrieved context. Low faithfulness indicates hallucination.

**Answer Relevancy** measures whether the generated answer directly addresses the user's question without off-topic filler.

**Token F1 and ROUGE-L** compare the generated answer against a human-written ground-truth reference answer using token-level F1 overlap and Longest Common Subsequence (LCS), providing fast, deterministic, zero-cost regression signals in CI pipelines.

## Statistical Rigor in Evaluation

Point estimates on small evaluation sets can be misleading. Production ML teams compute **bootstrap confidence intervals** (e.g., 1,000 resamples for 95% CI) to determine whether a new chunking or retrieval strategy yields a statistically meaningful improvement. In addition, **tail latency percentiles (p50, p95, p99)** are tracked separately for retrieval and generation stages to enforce production SLA budgets.
