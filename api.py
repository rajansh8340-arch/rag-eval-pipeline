"""FastAPI REST inference & evaluation metrics microservice.

Launch:
    uvicorn api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.generator import get_generator
from src.ingestion import get_chunker, load_documents
from src.retriever import ChromaRetriever

app = FastAPI(
    title="RAG Evaluation Pipeline API",
    version="1.0.0",
    description="Production RAG inference with Parent-Child chunking, Hybrid RRF, and Stage-2 reranking.",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, description="User query")
    chunk_strategy: Literal["fixed", "semantic", "parent_child"] = "parent_child"
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    query_transform: Literal["none", "multi_query"] = "multi_query"
    rerank: bool = True
    top_k: int = Field(default=3, ge=1, le=10)
    llm_provider: Literal["mock", "gemini", "openai", "ollama"] = "mock"
    llm_model: str = "gemini-2.5-flash"


class Citation(BaseModel):
    chunk_id: str
    doc_id: str
    score: float
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    retrieval_ms: float
    generation_ms: float


@app.get("/health")
def health() -> Dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query_rag(req: QueryRequest) -> QueryResponse:
    """Run RAG retrieval + grounded generation for a single query."""
    t0 = time.perf_counter()
    docs = load_documents("data/docs")
    chunks = get_chunker({"strategy": req.chunk_strategy}).chunk(docs)

    with tempfile.TemporaryDirectory() as tmp_dir:
        retriever = ChromaRetriever(
            collection_name="api_ephemeral",
            persist_dir=tmp_dir,
            mode=req.retrieval_mode,
            rerank=req.rerank,
            query_transform=req.query_transform,
        )
        retriever.index_chunks(chunks)
        hits = retriever.retrieve(req.question, top_k=req.top_k)
        retriever.reset()

    retrieval_ms = round((time.perf_counter() - t0) * 1000, 2)
    context = "\n\n".join(h.metadata.get("parent_text") or h.text for h in hits)

    t1 = time.perf_counter()
    try:
        generator = get_generator({"provider": req.llm_provider, "model": req.llm_model})
        answer = generator.generate(req.question, context)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}") from exc
    generation_ms = round((time.perf_counter() - t1) * 1000, 2)

    citations = [
        Citation(
            chunk_id=h.chunk_id,
            doc_id=h.doc_id,
            score=h.score,
            excerpt=h.text[:220],
        )
        for h in hits
    ]
    return QueryResponse(
        answer=answer,
        citations=citations,
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
    )


@app.get("/metrics/latest")
def latest_metrics() -> Dict[str, Any]:
    """Return aggregate metrics from the latest JSON report in ``reports/``."""
    reports = sorted(Path("reports").glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not reports:
        raise HTTPException(status_code=404, detail="No evaluation reports found.")
    latest = json.loads(reports[-1].read_text(encoding="utf-8"))
    return {
        "experiment_name": latest.get("experiment_name"),
        "timestamp": latest.get("timestamp"),
        "aggregate_metrics": latest.get("aggregate_metrics"),
        "latency_summary": latest.get("latency_summary"),
        "cost_summary": latest.get("cost_summary"),
    }
