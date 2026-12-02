# RAG Evaluation Pipeline

A **production-grade, reproducible** Retrieval-Augmented Generation evaluation framework with configurable chunking strategies, deterministic embeddings, hard retrieval metrics, LLM-as-a-judge scoring, and an interactive Streamlit dashboard.

```
┌─────────────────────────────────────────────────────────────────────┐
│                        RAG Eval Pipeline                            │
│                                                                     │
│  ┌──────────┐    ┌──────────┐    ┌───────────┐    ┌──────────────┐ │
│  │  YAML    │───▶│ Ingestion│───▶│  ChromaDB │───▶│  LLM Gen     │ │
│  │  Config  │    │ + Chunk  │    │  Retrieval│    │  (Mock/API)  │ │
│  └──────────┘    └──────────┘    └───────────┘    └──────┬───────┘ │
│       │               │               │                  │         │
│       │          Fixed / Semantic      │           ┌──────▼───────┐ │
│       │          Chunking         top-k search     │   Metrics    │ │
│       │                                │           │  R@K MRR     │ │
│       │                                │           │  NDCG Faith  │ │
│       │                                │           │  Relevancy   │ │
│       │                                │           └──────┬───────┘ │
│       │                                │                  │         │
│       ▼                                ▼                  ▼         │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                 reports/*.json + *.csv                       │   │
│  └────────────────────────┬────────────────────────────────────┘   │
│                           │                                        │
│                    ┌──────▼───────┐                                 │
│                    │  Streamlit   │                                 │
│                    │  Dashboard   │                                 │
│                    └──────────────┘                                 │
└─────────────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
# or
make install
```

### 2. Run evaluation (zero-cost mock mode)

```bash
python run_eval.py --config configs/fixed_chunk.yaml --mock-llm
python run_eval.py --config configs/semantic_chunk.yaml --mock-llm
# or
make eval-all
```

### 3. Run tests

```bash
python -m pytest tests/ -v --tb=short
# or
make test
```

### 4. Launch dashboard

```bash
streamlit run app.py
# or
make ui
```

## Project Structure

```
rag-eval-pipeline/
├── configs/
│   ├── fixed_chunk.yaml          # Fixed-size 500-char chunks, 50-char overlap
│   └── semantic_chunk.yaml       # Sentence-window chunks (5 sentences, 1 overlap)
├── data/
│   ├── docs/                     # 2 sample technical markdown files
│   │   ├── transformer_architecture.md
│   │   └── vector_databases.md
│   └── eval_dataset.json         # 10 Q&A pairs with ground_truth & expected_doc_id
├── src/
│   ├── __init__.py
│   ├── ingestion.py              # PDF/Markdown loader + 2 chunking strategies
│   ├── retriever.py              # ChromaDB + sentence-transformers wrapper
│   ├── generator.py              # Mock / OpenAI / Ollama / Gemini generators
│   ├── metrics.py                # Recall@K, MRR, NDCG@K (exact math)
│   └── pipeline.py               # End-to-end orchestrator
├── tests/
│   └── test_metrics_and_retrieval.py
├── reports/                      # Auto-generated timestamped JSON + CSV reports
├── app.py                        # Streamlit dashboard
├── run_eval.py                   # CLI entrypoint
├── Makefile
├── requirements.txt
└── README.md
```

## Configuration

All hyperparameters are driven by YAML:

| Parameter | fixed_chunk.yaml | semantic_chunk.yaml |
|-----------|-----------------|-------------------|
| `chunking.strategy` | `fixed` | `semantic` |
| `chunking.chunk_size` | `500` | — |
| `chunking.chunk_overlap` | `50` | — |
| `chunking.max_sentences` | — | `5` |
| `chunking.sentence_overlap` | — | `1` |
| `embedding.model` | `all-MiniLM-L6-v2` | `all-MiniLM-L6-v2` |
| `retrieval.top_k` | `3` | `3` |
| `llm.provider` | `mock` | `mock` |
| `seed` | `42` | `42` |

### LLM Providers

| Provider | Config value | Requires |
|----------|-------------|----------|
| Mock (zero-cost) | `mock` | Nothing |
| OpenAI | `openai` | `OPENAI_API_KEY` in `.env` |
| Ollama (local) | `ollama` | Ollama running on `localhost:11434` |
| Google Gemini | `gemini` | `GEMINI_API_KEY` in `.env` |

## Metrics

### Retrieval Metrics (exact math)

| Metric | Formula | Range |
|--------|---------|-------|
| **Recall@K** | 1 if relevant doc in top-K, else 0 | [0, 1] |
| **MRR** | 1 / rank of first relevant doc | [0, 1] |
| **NDCG@K** | DCG@K / IDCG@K with log₂ discounting | [0, 1] |

### Generation Metrics (LLM-as-judge)

| Metric | What it measures |
|--------|-----------------|
| **Faithfulness** | Is the answer grounded in retrieved context? |
| **Answer Relevancy** | Does the answer address the question? |

## Sample Benchmark Results (20-Query Eval Suite: 16 Answerable + 4 Adversarial, 4 Docs)

| Experiment | Recall@K | Precision@K | MRR | NDCG@K | Faithfulness | Token F1 | Abstention | Ret p95 (ms) | Chunks |
|-----------|---------|------------|-----|--------|-------------|----------|-----------|-------------|--------|
| `fixed_chunk` | 0.9375 | 0.7917 | 0.9375 | 0.9375 | 0.7901 | 0.3947 | 1.0000 | 0.15 | 42 |
| `semantic_chunk` | 1.0000 | 0.8333 | 0.9688 | 0.9769 | 0.8264 | 0.4131 | 1.0000 | 0.20 | 35 |
| `hybrid_rerank` | 1.0000 | 0.8333 | 1.0000 | 1.0000 | 0.8284 | 0.4418 | 1.0000 | 0.80 | 35 |
| `parent_child_hybrid` | 1.0000 | 0.8333 | 1.0000 | 1.0000 | 0.8022 | 0.4259 | 1.0000 | 1.11 | 67 |

### FastAPI Microservice & Docker

```bash
# Run REST inference API
python -m uvicorn api:app --host 0.0.0.0 --port 8000

# Build & run with Docker
docker build -t rag-eval-pipeline .
docker run -p 8501:8501 -p 8000:8000 --env-file .env rag-eval-pipeline
```

> **Note:** Exact values depend on embedding backend and LLM provider. In `--mock-llm`
> mode, Faithfulness/Relevancy use deterministic heuristics while Token F1 and ROUGE-L
> measure exact overlap against ground-truth answers.

## Reproducibility

- **Random seeds** are set for Python `random`, NumPy, and are propagated to all stochastic components.
- **Embedding model** (`all-MiniLM-L6-v2`) is explicitly pinned — ChromaDB never falls back to its default.
- **Deterministic chunking** — identical inputs always produce byte-identical chunks.
- **Sorted file loading** — documents are loaded in filename order.

## License

MIT
