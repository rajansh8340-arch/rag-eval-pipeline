# Retrieval-Augmented Generation (RAG) Architectures

Retrieval-Augmented Generation (RAG) combines parametric knowledge stored in a Large Language Model's weights with non-parametric knowledge retrieved from an external corpus at inference time. This hybrid design mitigates hallucinations, enables real-time knowledge updates without retraining, and provides verifiable source citations.

## Naive RAG vs. Advanced RAG

Naive RAG follows a simple three-step pipeline: index documents as fixed-size chunks, retrieve the top-k chunks by dense vector similarity, andstuff them into the LLM prompt. While easy to prototype, Naive RAG suffers from low precision (irrelevant chunks dilute context), low recall (semantic mismatch on exact acronyms or rare entities), and lost-in-the-middle degradation when many chunks are concatenated.

Advanced RAG addresses these failure modes with pre-retrieval, retrieval, and post-retrieval optimizations. Pre-retrieval techniques include query rewriting, HyDE (Hypothetical Document Embeddings), and metadata filtering. Retrieval optimizations combine dense embeddings with sparse lexical search (BM25). Post-retrieval optimizations apply cross-encoder reranking and context compression before generation.

## Hybrid Search and Reciprocal Rank Fusion (RRF)

Dense vector search excels at semantic paraphrases ("car" vs. "automobile") but often struggles with exact identifiers, error codes, or domain-specific acronyms (e.g., "HNSW", "ALiBi", "WinError 4551"). Sparse lexical algorithms such as Okapi BM25 excel at exact term matching using term frequency (TF), inverse document frequency (IDF), and document length normalization.

Hybrid search runs both dense vector retrieval and sparse BM25 retrieval in parallel and merges their ranked lists using Reciprocal Rank Fusion (RRF):

RRF_score(d) = Σ_{r ∈ R} 1 / (k + rank_r(d))

where k is a smoothing constant (typically k = 60) and rank_r(d) is the 1-indexed rank of document d in retriever r. RRF is scale-invariant: it does not require normalizing raw cosine similarities against unbounded BM25 scores, making it robust across heterogeneous corpora.

## Two-Stage Retrieval and Reranking

In production RAG systems, retrieval is typically split into two stages:
1. **Candidate Generation (Stage 1):** A fast bi-encoder or hybrid retriever fetches top-N candidates (e.g., N = 20–50) with sub-50ms latency.
2. **Reranking (Stage 2):** A higher-precision cross-encoder or multi-signal scorer jointly encodes the (query, chunk) pair to produce fine-grained relevance scores and prunes down to the final top-K chunks (e.g., K = 3–5).

Two-stage retrieval consistently improves Mean Reciprocal Rank (MRR) and NDCG@K by 10–25% compared to single-stage bi-encoder retrieval.

## Chunking Tradeoffs

Fixed-size character chunking is fast and predictable but frequently splits sentences or code blocks mid-thought. Semantic or sentence-window chunking preserves syntactic boundaries and local coherence, improving both retrieval precision and LLM faithfulness. Parent-child (small-to-big) chunking indexes small child sentences for sharp retrieval while returning the surrounding parent window to the generator.
