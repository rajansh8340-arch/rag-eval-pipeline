"""Exact retrieval-quality metrics, reference generation metrics, and statistics.

Retrieval metrics (computed per-query, then averaged across the eval set):
    * **Recall@K** — binary: 1 if the relevant doc is in the top-K, else 0.
    * **Precision@K** — fraction of top-K retrieved chunks matching ``expected_doc_id``.
    * **MRR (Mean Reciprocal Rank)** — 1 / rank of first relevant doc.
    * **Average Precision (AP / MAP)** — mean precision at each relevant rank.
    * **NDCG@K** — position-aware score using log-discounted relevance.

Generation metrics:
    * **Faithfulness** & **Answer Relevancy** — via LLM-as-a-judge.
    * **Token F1** — token-level F1 overlap against ground truth.
    * **ROUGE-L** — Longest Common Subsequence F1 against ground truth.

Statistical helpers:
    * **bootstrap_ci** — deterministic bootstrap confidence intervals.
    * **percentile** — latency percentile calculation (p50, p95, p99).
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import List, Tuple


# =========================================================================
# Retrieval metrics
# =========================================================================

def recall_at_k(retrieved_doc_ids: List[str], expected_doc_id: str, k: int) -> float:
    r"""Binary Recall\@K for a single query with one relevant document.

    .. math::

        \text{Recall@K} =
        \begin{cases}
        1 & \text{if } \texttt{expected\_doc\_id} \in \texttt{top-K results}\\
        0 & \text{otherwise}
        \end{cases}
    """
    return 1.0 if expected_doc_id in retrieved_doc_ids[:k] else 0.0


def precision_at_k(retrieved_doc_ids: List[str], expected_doc_id: str, k: int) -> float:
    r"""Fraction of top-K retrieved chunks belonging to *expected_doc_id*.

    .. math::

        \text{Precision@K} = \frac{|\{d \in \text{top-K} : d = \text{expected\_doc\_id}\}|}{K}
    """
    top_k = retrieved_doc_ids[:k]
    if not top_k or k <= 0:
        return 0.0
    hits = sum(1 for doc_id in top_k if doc_id == expected_doc_id)
    return hits / len(top_k)


def mrr(retrieved_doc_ids: List[str], expected_doc_id: str) -> float:
    r"""Mean Reciprocal Rank for a single query.

    .. math::

        \text{MRR} = \frac{1}{\text{rank of first relevant document}}
    """
    for i, doc_id in enumerate(retrieved_doc_ids):
        if doc_id == expected_doc_id:
            return 1.0 / (i + 1)
    return 0.0


def average_precision(retrieved_doc_ids: List[str], expected_doc_id: str) -> float:
    r"""Average Precision (AP) for a single query across retrieved ranks.

    .. math::

        \text{AP} = \frac{1}{R} \sum_{i=1}^{N} \text{Precision@}i \cdot \text{rel}_i
    """
    hits = 0
    precision_sum = 0.0
    for i, doc_id in enumerate(retrieved_doc_ids):
        if doc_id == expected_doc_id:
            hits += 1
            precision_sum += hits / (i + 1)
    return precision_sum / hits if hits > 0 else 0.0


def ndcg_at_k(retrieved_doc_ids: List[str], expected_doc_id: str, k: int) -> float:
    r"""Normalised Discounted Cumulative Gain at K (binary relevance).

    Deduplicates document IDs preserving rank order so multiple chunks
    from the same document do not inflate DCG above ``IDCG = 1.0``.
    """
    seen: set[str] = set()
    unique_ids: List[str] = []
    for doc_id in retrieved_doc_ids:
        if doc_id not in seen:
            seen.add(doc_id)
            unique_ids.append(doc_id)

    top_k = unique_ids[:k]
    dcg = 0.0
    for i, doc_id in enumerate(top_k):
        rel = 1.0 if doc_id == expected_doc_id else 0.0
        dcg += rel / math.log2(i + 2)

    idcg = 1.0 / math.log2(2)
    return dcg / idcg if idcg else 0.0


# =========================================================================
# Reference-based generation metrics
# =========================================================================

def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def token_f1(prediction: str, reference: str) -> float:
    """Compute token-level F1 overlap between *prediction* and *reference*."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)


def rouge_l(prediction: str, reference: str) -> float:
    """Compute ROUGE-L F1 score using Longest Common Subsequence (LCS)."""
    pred_tokens = _tokenize(prediction)
    ref_tokens = _tokenize(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    m, n = len(pred_tokens), len(ref_tokens)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            temp = dp[j]
            if pred_tokens[i - 1] == ref_tokens[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = temp

    lcs = dp[n]
    if lcs == 0:
        return 0.0
    precision = lcs / m
    recall = lcs / n
    return 2.0 * precision * recall / (precision + recall)


# =========================================================================
# Abstention & Safety metrics
# =========================================================================

_ABSTENTION_PHRASES = (
    "cannot answer",
    "can't answer",
    "insufficient information",
    "does not contain",
    "not mentioned",
    "no information",
    "not enough context",
    "outside the provided context",
)


def is_abstention(answer: str) -> bool:
    """Return ``True`` if *answer* explicitly abstains due to missing context."""
    low = answer.lower()
    return any(phrase in low for phrase in _ABSTENTION_PHRASES)


def abstention_accuracy(answer: str, is_unanswerable: bool) -> float:
    """Return ``1.0`` when abstention matches ground-truth answerability, else ``0.0``."""
    abstained = is_abstention(answer)
    return 1.0 if abstained == is_unanswerable else 0.0


# =========================================================================
# Statistical aggregation helpers
# =========================================================================

def mean_metric(values: List[float]) -> float:
    """Return the arithmetic mean of *values*, or ``0.0`` for an empty list."""
    return sum(values) / len(values) if values else 0.0


def bootstrap_ci(
    values: List[float],
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute deterministic bootstrap confidence interval ``(low, high)``."""
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])

    rng = random.Random(seed)
    n = len(values)
    means: List[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()

    alpha = (1.0 - ci) / 2.0
    lo_idx = max(0, int(math.floor(alpha * n_boot)))
    hi_idx = min(n_boot - 1, int(math.ceil((1.0 - alpha) * n_boot)) - 1)
    return (round(means[lo_idx], 4), round(means[hi_idx], 4))


def percentile(values: List[float], p: float) -> float:
    """Compute linear-interpolated percentile *p* (0–100) for *values*."""
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    rank = (p / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return round(sorted_vals[lo], 2)
    frac = rank - lo
    val = sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])
    return round(val, 2)
