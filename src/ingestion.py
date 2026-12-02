"""Document ingestion and chunking strategies for the RAG pipeline.

Supports loading PDF, Markdown, and plain-text files, then splitting them
into chunks using:
    * ``fixed``        — fixed-size character windows with overlap
    * ``semantic``     — sentence-boundary sliding windows
    * ``parent_child`` — small-to-big: indexes sharp child windows while
                         attaching the larger parent window in metadata
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class Document:
    """A single loaded document."""

    doc_id: str
    text: str
    source: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    """A document chunk ready for indexing."""

    chunk_id: str
    doc_id: str
    text: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Document loader
# ---------------------------------------------------------------------------

def load_documents(docs_dir: str) -> List[Document]:
    """Load all Markdown, text, and PDF documents from *docs_dir*.

    Files are sorted by name for reproducibility.
    """
    documents: List[Document] = []
    docs_path = Path(docs_dir)

    for filepath in sorted(docs_path.glob("*")):
        if filepath.suffix.lower() in (".md", ".txt", ".markdown"):
            text = filepath.read_text(encoding="utf-8")
            documents.append(Document(
                doc_id=filepath.stem,
                text=text,
                source=str(filepath),
                metadata={"filename": filepath.name, "extension": filepath.suffix},
            ))
        elif filepath.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore[import-untyped]

                reader = PdfReader(str(filepath))
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
                documents.append(Document(
                    doc_id=filepath.stem,
                    text=text,
                    source=str(filepath),
                    metadata={"filename": filepath.name, "extension": filepath.suffix},
                ))
            except ImportError:
                print(f"[WARN] pypdf not installed — skipping {filepath.name}")

    return documents


def load_uploaded_document(filename: str, content_bytes: bytes) -> Document:
    """Parse a single uploaded ``.pdf``, ``.txt``, or ``.md`` file into a :class:`Document`.

    Raises:
        ValueError: If the file extension is unsupported or no text could be extracted.
    """
    path = Path(filename)
    ext = path.suffix.lower()

    if ext in (".md", ".txt", ".markdown"):
        text = content_bytes.decode("utf-8", errors="replace")
    elif ext == ".pdf":
        from pypdf import PdfReader  # type: ignore[import-untyped]

        reader = PdfReader(io.BytesIO(content_bytes))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Expected .pdf, .txt, or .md.")

    if not text.strip():
        raise ValueError(f"No readable text could be extracted from '{filename}'.")

    return Document(
        doc_id=path.stem,
        text=text,
        source=filename,
        metadata={"filename": filename, "extension": ext, "uploaded": True},
    )


# ---------------------------------------------------------------------------
# Chunking strategies
# ---------------------------------------------------------------------------

def _split_sentences(text: str) -> List[str]:
    """Deterministic sentence splitter using regex."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


class FixedSizeChunker:
    """Split documents into fixed-size character windows with overlap."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk(self, documents: List[Document]) -> List[Chunk]:
        """Chunk *documents* into fixed-size pieces."""
        chunks: List[Chunk] = []
        for doc in documents:
            text = doc.text
            start = 0
            idx = 0
            while start < len(text):
                end = start + self.chunk_size
                piece = text[start:end]
                if piece.strip():
                    chunks.append(Chunk(
                        chunk_id=f"{doc.doc_id}_fixed_{idx}",
                        doc_id=doc.doc_id,
                        text=piece,
                        chunk_index=idx,
                        metadata={
                            "doc_id": doc.doc_id,
                            "source": doc.source,
                            "strategy": "fixed",
                            "chunk_size": self.chunk_size,
                            "chunk_overlap": self.chunk_overlap,
                            "start_char": start,
                            "end_char": min(end, len(text)),
                        },
                    ))
                    idx += 1
                step = max(1, self.chunk_size - self.chunk_overlap)
                start += step
        return chunks


class SemanticChunker:
    """Split documents on sentence boundaries with a sliding window."""

    def __init__(self, max_sentences: int = 5, sentence_overlap: int = 1) -> None:
        self.max_sentences = max_sentences
        self.sentence_overlap = sentence_overlap

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        return _split_sentences(text)

    def chunk(self, documents: List[Document]) -> List[Chunk]:
        """Chunk *documents* by sentence windows."""
        chunks: List[Chunk] = []
        for doc in documents:
            sentences = _split_sentences(doc.text)
            start = 0
            idx = 0
            while start < len(sentences):
                end = min(start + self.max_sentences, len(sentences))
                piece = " ".join(sentences[start:end])
                if piece.strip():
                    chunks.append(Chunk(
                        chunk_id=f"{doc.doc_id}_semantic_{idx}",
                        doc_id=doc.doc_id,
                        text=piece,
                        chunk_index=idx,
                        metadata={
                            "doc_id": doc.doc_id,
                            "source": doc.source,
                            "strategy": "semantic",
                            "max_sentences": self.max_sentences,
                            "sentence_overlap": self.sentence_overlap,
                            "start_sentence": start,
                            "end_sentence": end,
                        },
                    ))
                    idx += 1
                step = max(1, self.max_sentences - self.sentence_overlap)
                start += step
        return chunks


class ParentChildChunker:
    """Small-to-big chunker: indexes sharp child sentences, stores parent window.

    Child chunks (``child_sentences``) are indexed for high-precision retrieval,
    while ``metadata["parent_text"]`` stores the broader surrounding context
    (``parent_sentences``) passed to the LLM generator.
    """

    def __init__(
        self,
        child_sentences: int = 2,
        parent_sentences: int = 6,
        stride: int = 2,
    ) -> None:
        self.child_sentences = child_sentences
        self.parent_sentences = parent_sentences
        self.stride = max(1, stride)

    def chunk(self, documents: List[Document]) -> List[Chunk]:
        """Chunk *documents* into child pieces with parent context metadata."""
        chunks: List[Chunk] = []
        half_pad = max(0, (self.parent_sentences - self.child_sentences) // 2)
        for doc in documents:
            sentences = _split_sentences(doc.text)
            start = 0
            idx = 0
            while start < len(sentences):
                c_end = min(start + self.child_sentences, len(sentences))
                child_text = " ".join(sentences[start:c_end])
                p_start = max(0, start - half_pad)
                p_end = min(len(sentences), p_start + self.parent_sentences)
                parent_text = " ".join(sentences[p_start:p_end])
                if child_text.strip():
                    chunks.append(Chunk(
                        chunk_id=f"{doc.doc_id}_pchild_{idx}",
                        doc_id=doc.doc_id,
                        text=child_text,
                        chunk_index=idx,
                        metadata={
                            "doc_id": doc.doc_id,
                            "source": doc.source,
                            "strategy": "parent_child",
                            "parent_text": parent_text,
                            "start_sentence": start,
                            "end_sentence": c_end,
                        },
                    ))
                    idx += 1
                start += self.stride
        return chunks


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_chunker(config: dict) -> FixedSizeChunker | SemanticChunker | ParentChildChunker:
    """Return a chunker instance based on the ``chunking`` config section."""
    strategy = config.get("strategy", "fixed")
    if strategy == "fixed":
        return FixedSizeChunker(
            chunk_size=config.get("chunk_size", 500),
            chunk_overlap=config.get("chunk_overlap", 50),
        )
    if strategy == "semantic":
        return SemanticChunker(
            max_sentences=config.get("max_sentences", 5),
            sentence_overlap=config.get("sentence_overlap", 1),
        )
    if strategy == "parent_child":
        return ParentChildChunker(
            child_sentences=config.get("child_sentences", 2),
            parent_sentences=config.get("parent_sentences", 6),
            stride=config.get("stride", 2),
        )
    raise ValueError(f"Unknown chunking strategy: {strategy}")
