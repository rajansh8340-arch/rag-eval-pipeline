"""Hybrid Retrieval Engine: Dense (ChromaDB / NumPy) + Okapi BM25 + RRF + Reranker.

Supports three retrieval modes:
    * ``dense``  — ChromaDB + ``all-MiniLM-L6-v2`` (with pure-NumPy fallback if
                   native DLLs such as ``cygrpc`` or ``torch_python.dll`` are
                   blocked by OS Application Control).
    * ``bm25``   — Exact Okapi BM25 sparse lexical retrieval.
    * ``hybrid`` — Parallel dense + BM25 fused with Reciprocal Rank Fusion (RRF),
                   optionally followed by Stage-2 multi-signal reranking.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.ingestion import Chunk


@dataclass
class RetrievalResult:
    """A single retrieval hit."""

    chunk_id: str
    doc_id: str
    text: str
    score: float
    metadata: Dict[str, Any] = field(default_factory=dict)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "that", "the", "this",
    "to", "was", "what", "when", "where", "which", "who", "why", "with",
})


def expand_query(query: str) -> List[str]:
    """Generate deterministic multi-query reformulations for RRF fusion."""
    tokens = _tokenize(query)
    keywords = [t for t in tokens if t not in _STOPWORDS]
    variants = [query]
    if keywords:
        variants.append(" ".join(keywords))
        if len(keywords) >= 3:
            variants.append(" ".join(keywords[::-1]))
    # Deduplicate preserving order
    seen: set[str] = set()
    return [v for v in variants if not (v in seen or seen.add(v))]


# ---------------------------------------------------------------------------
# Sparse Okapi BM25 Index
# ---------------------------------------------------------------------------

class BM25Index:
    """Pure-Python/NumPy Okapi BM25 retriever (``k1=1.5, b=0.75``)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._chunks: List[Chunk] = []
        self._doc_freqs: Dict[str, int] = {}
        self._tf: List[Counter[str]] = []
        self._doc_lens: List[int] = []
        self._avgdl: float = 0.0

    def index(self, chunks: List[Chunk]) -> None:
        """Build inverted statistics over *chunks*."""
        self._chunks = list(chunks)
        self._doc_freqs = {}
        self._tf = []
        self._doc_lens = []

        for chunk in chunks:
            tokens = _tokenize(chunk.text)
            counts = Counter(tokens)
            self._tf.append(counts)
            self._doc_lens.append(len(tokens))
            for term in counts.keys():
                self._doc_freqs[term] = self._doc_freqs.get(term, 0) + 1

        self._avgdl = (
            sum(self._doc_lens) / len(self._doc_lens) if self._doc_lens else 1.0
        )

    def query(self, query_text: str, top_k: int = 3) -> List[RetrievalResult]:
        """Score all chunks with Okapi BM25 and return top *top_k*."""
        if not self._chunks:
            return []

        q_tokens = _tokenize(query_text)
        n_docs = len(self._chunks)
        scores = np.zeros(n_docs, dtype=np.float64)

        for term in q_tokens:
            df = self._doc_freqs.get(term, 0)
            if df == 0:
                continue
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for idx, tf_map in enumerate(self._tf):
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                dl = self._doc_lens[idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-9)))
                scores[idx] += idf * ((tf * (self.k1 + 1.0)) / denom)

        top_indices = np.argsort(-scores)[:top_k]
        results: List[RetrievalResult] = []
        for idx in top_indices:
            chunk = self._chunks[int(idx)]
            results.append(
                RetrievalResult(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    text=chunk.text,
                    score=round(float(scores[int(idx)]), 6),
                    metadata=dict(chunk.metadata),
                )
            )
        return results


# ---------------------------------------------------------------------------
# Reciprocal Rank Fusion + Stage-2 Reranker
# ---------------------------------------------------------------------------

def reciprocal_rank_fusion(
    ranked_lists: List[List[RetrievalResult]],
    rrf_k: int = 60,
    top_k: int = 10,
) -> List[RetrievalResult]:
    r"""Merge multiple ranked result lists using Reciprocal Rank Fusion (RRF).

    .. math::

        \text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}
    """
    fused_scores: Dict[str, float] = {}
    by_id: Dict[str, RetrievalResult] = {}

    for results in ranked_lists:
        for rank, res in enumerate(results, start=1):
            fused_scores[res.chunk_id] = fused_scores.get(res.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            if res.chunk_id not in by_id:
                by_id[res.chunk_id] = res

    ordered = sorted(fused_scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return [
        RetrievalResult(
            chunk_id=cid,
            doc_id=by_id[cid].doc_id,
            text=by_id[cid].text,
            score=round(score, 6),
            metadata=dict(by_id[cid].metadata),
        )
        for cid, score in ordered
    ]


def rerank_candidates(
    query: str,
    candidates: List[RetrievalResult],
    top_k: int = 3,
) -> List[RetrievalResult]:
    """Stage-2 multi-signal reranker over candidate chunks.

    Combines Stage-1 normalized score, exact query-term coverage, and
    adjacent-bigram overlap to promote precision at top ranks.
    """
    if not candidates:
        return []

    q_tokens = _tokenize(query)
    q_set = set(q_tokens)
    q_bigrams = set(zip(q_tokens, q_tokens[1:])) if len(q_tokens) >= 2 else set()

    max_s1 = max((c.score for c in candidates), default=1.0) or 1.0
    reranked: List[RetrievalResult] = []
    for cand in candidates:
        c_tokens = _tokenize(cand.text)
        c_set = set(c_tokens)
        c_bigrams = set(zip(c_tokens, c_tokens[1:])) if len(c_tokens) >= 2 else set()

        s1_norm = cand.score / max_s1
        term_cov = len(q_set & c_set) / max(len(q_set), 1)
        bigram_cov = len(q_bigrams & c_bigrams) / max(len(q_bigrams), 1) if q_bigrams else 0.0

        final_score = 0.50 * s1_norm + 0.35 * term_cov + 0.15 * bigram_cov
        reranked.append(
            RetrievalResult(
                chunk_id=cand.chunk_id,
                doc_id=cand.doc_id,
                text=cand.text,
                score=round(final_score, 6),
                metadata=dict(cand.metadata),
            )
        )

    reranked.sort(key=lambda r: (-r.score, r.chunk_id))
    return reranked[:top_k]


# ---------------------------------------------------------------------------
# Pure-NumPy Fallback Vector Store
# ---------------------------------------------------------------------------

class _DeterministicNumpyEmbedder:
    """Pure-NumPy deterministic hashed bag-of-words + char-trigram embedder."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def embed(self, texts: List[str]) -> np.ndarray:
        """Embed *texts* into L2-normalised float32 vectors of shape ``(N, dim)``."""
        vecs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = _tokenize(text)
            features = list(tokens)
            for tok in tokens:
                if len(tok) >= 3:
                    features.extend(tok[i : i + 3] for i in range(len(tok) - 2))
            for feat in features:
                digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
                idx = int.from_bytes(digest[:4], "little") % self.dim
                sign = 1.0 if (digest[4] & 1) == 0 else -1.0
                vecs[row, idx] += sign
            norm = float(np.linalg.norm(vecs[row]))
            if norm > 0.0:
                vecs[row] /= norm
        return vecs


class _LocalNumpyCollection:
    """Persistent JSON + NumPy fallback collection matching ChromaRetriever needs."""

    def __init__(self, name: str, persist_dir: str, dim: int = 384) -> None:
        self.name = name
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._store_path = self.persist_dir / f"{name}.json"
        self._embedder = _DeterministicNumpyEmbedder(dim=dim)
        self._records: List[Dict[str, Any]] = []
        self._embeddings: np.ndarray = np.zeros((0, dim), dtype=np.float32)
        self._load()

    def _load(self) -> None:
        if self._store_path.exists():
            data = json.loads(self._store_path.read_text(encoding="utf-8"))
            self._records = data.get("records", [])
            embs = data.get("embeddings", [])
            if embs:
                self._embeddings = np.asarray(embs, dtype=np.float32)

    def _save(self) -> None:
        payload = {
            "records": self._records,
            "embeddings": self._embeddings.tolist(),
        }
        self._store_path.write_text(json.dumps(payload), encoding="utf-8")

    def count(self) -> int:
        return len(self._records)

    def add(self, ids: List[str], documents: List[str], metadatas: List[Dict[str, Any]]) -> None:
        self._records = [
            {"id": cid, "document": doc, "metadata": meta}
            for cid, doc, meta in zip(ids, documents, metadatas)
        ]
        self._embeddings = self._embedder.embed(documents)
        self._save()

    def query(self, query_text: str, n_results: int) -> List[RetrievalResult]:
        if not self._records:
            return []
        q_vec = self._embedder.embed([query_text])[0]
        sims = self._embeddings @ q_vec
        top_indices = np.argsort(-sims)[:n_results]
        results: List[RetrievalResult] = []
        for idx in top_indices:
            rec = self._records[int(idx)]
            meta = rec["metadata"]
            results.append(
                RetrievalResult(
                    chunk_id=rec["id"],
                    doc_id=meta.get("doc_id", ""),
                    text=rec["document"],
                    score=round(float(sims[int(idx)]), 6),
                    metadata=meta,
                )
            )
        return results

    def reset(self) -> None:
        self._records = []
        self._embeddings = np.zeros((0, self._embedder.dim), dtype=np.float32)
        if self._store_path.exists():
            self._store_path.unlink()


# ---------------------------------------------------------------------------
# Unified Retriever
# ---------------------------------------------------------------------------

class ChromaRetriever:
    """Manage dense, BM25, or hybrid RRF + reranked retrieval.

    Args:
        collection_name: Name of the ChromaDB collection.
        persist_dir:     Directory for persistent storage.
        embedding_model: HuggingFace model id for ``SentenceTransformerEmbeddingFunction``.
        seed:            Random seed set before any stochastic operation.
        mode:            Retrieval mode (``dense``, ``bm25``, or ``hybrid``).
        rrf_k:           Reciprocal Rank Fusion smoothing constant.
        rerank:          Whether to apply Stage-2 reranking.
        candidate_k:     Stage-1 candidate pool size when ``rerank=True``.
    """

    def __init__(
        self,
        collection_name: str = "default",
        persist_dir: str = "data/chromadb",
        embedding_model: str = "all-MiniLM-L6-v2",
        seed: int = 42,
        mode: str = "dense",
        rrf_k: int = 60,
        rerank: bool = False,
        candidate_k: int = 10,
        query_transform: str = "none",
    ) -> None:
        random.seed(seed)
        np.random.seed(seed)

        self.embedding_model = embedding_model
        self.mode = mode
        self.rrf_k = rrf_k
        self.rerank = rerank
        self.candidate_k = candidate_k
        self.query_transform = query_transform
        self._bm25 = BM25Index()
        self._backend = "chromadb"
        self._fallback_collection: _LocalNumpyCollection | None = None
        os.makedirs(persist_dir, exist_ok=True)

        try:
            import chromadb
            from chromadb.utils.embedding_functions import (
                SentenceTransformerEmbeddingFunction,
            )

            self._ef = SentenceTransformerEmbeddingFunction(model_name=embedding_model)
            self._client = chromadb.PersistentClient(path=persist_dir)
            self.collection = self._client.get_or_create_collection(
                name=collection_name,
                embedding_function=self._ef,
                metadata={"hnsw:space": "cosine"},
            )
        except (ImportError, OSError, ValueError) as exc:
            print(
                f"[WARN] ChromaDB/SentenceTransformers unavailable ({exc}); "
                "using deterministic pure-NumPy vector store fallback."
            )
            self._backend = "numpy_fallback"
            self._fallback_collection = _LocalNumpyCollection(
                name=collection_name,
                persist_dir=persist_dir,
            )

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_chunks(self, chunks: List[Chunk]) -> int:
        """Upsert *chunks* into the dense store and BM25 index."""
        if not chunks:
            return 0

        self._bm25.index(chunks)

        ids = [c.chunk_id for c in chunks]
        documents = [c.text for c in chunks]
        metadatas = []
        for c in chunks:
            meta: Dict[str, Any] = {
                k: (str(v) if not isinstance(v, (str, int, float, bool)) else v)
                for k, v in c.metadata.items()
            }
            meta["doc_id"] = c.doc_id
            meta["chunk_index"] = c.chunk_index
            metadatas.append(meta)

        if self._backend == "numpy_fallback" and self._fallback_collection is not None:
            self._fallback_collection.add(ids=ids, documents=documents, metadatas=metadatas)
            return len(chunks)

        if self.collection.count() > 0:
            existing_ids = self.collection.get()["ids"]
            if existing_ids:
                self.collection.delete(ids=existing_ids)

        batch = 5000
        for i in range(0, len(ids), batch):
            self.collection.add(
                ids=ids[i : i + batch],
                documents=documents[i : i + batch],
                metadatas=metadatas[i : i + batch],
            )
        return len(chunks)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def _retrieve_dense(self, query: str, n_results: int) -> List[RetrievalResult]:
        if self._backend == "numpy_fallback" and self._fallback_collection is not None:
            n = min(n_results, max(self._fallback_collection.count(), 1))
            return self._fallback_collection.query(query_text=query, n_results=n)

        n = min(n_results, max(self.collection.count(), 1))
        raw = self.collection.query(query_texts=[query], n_results=n)

        results: List[RetrievalResult] = []
        if raw and raw["ids"] and raw["ids"][0]:
            for i, cid in enumerate(raw["ids"][0]):
                meta = raw["metadatas"][0][i] if raw["metadatas"] else {}
                dist = raw["distances"][0][i] if raw["distances"] else 0.0
                results.append(
                    RetrievalResult(
                        chunk_id=cid,
                        doc_id=meta.get("doc_id", ""),
                        text=(raw["documents"][0][i] if raw["documents"] else ""),
                        score=round(1.0 - dist, 6),
                        metadata=meta,
                    )
                )
        return results

    def _retrieve_single(self, query: str, fetch_k: int) -> List[RetrievalResult]:
        if self.mode == "bm25":
            return self._bm25.query(query, top_k=fetch_k)
        if self.mode == "hybrid":
            dense_hits = self._retrieve_dense(query, n_results=fetch_k)
            bm25_hits = self._bm25.query(query, top_k=fetch_k)
            return reciprocal_rank_fusion(
                [dense_hits, bm25_hits],
                rrf_k=self.rrf_k,
                top_k=fetch_k,
            )
        return self._retrieve_dense(query, n_results=fetch_k)

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievalResult]:
        """Return the *top_k* most-relevant chunks for *query*."""
        fetch_k = max(top_k, self.candidate_k) if self.rerank else top_k

        if self.query_transform == "multi_query":
            queries = expand_query(query)
            ranked_lists = [self._retrieve_single(q, fetch_k) for q in queries]
            candidates = reciprocal_rank_fusion(ranked_lists, rrf_k=self.rrf_k, top_k=fetch_k)
        else:
            candidates = self._retrieve_single(query, fetch_k)

        if self.rerank:
            return rerank_candidates(query, candidates, top_k=top_k)
        return candidates[:top_k]

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Delete the entire collection from storage."""
        if self._backend == "numpy_fallback" and self._fallback_collection is not None:
            self._fallback_collection.reset()
            return
        try:
            self._client.delete_collection(self.collection.name)
        except Exception:
            pass
