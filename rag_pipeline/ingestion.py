"""
ContextForge RAG — Document Ingestion Pipeline

Orchestrates the full ingest flow:
  File → Text Extraction → Chunking → Embedding → FAISS + BM25 indexing → Save
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional
from uuid import uuid4

from rag_pipeline.chunker import SemanticChunker
from rag_pipeline.embedder import get_embedder
from rag_pipeline.vector_store import get_vector_store
from rag_pipeline.bm25_index import get_bm25_index

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """End-to-end document ingestion pipeline."""

    def __init__(self) -> None:
        self._chunker: Optional[SemanticChunker] = None

    def _get_chunker(self) -> SemanticChunker:
        if self._chunker is None:
            from backend.config import get_settings
            s = get_settings()
            self._chunker = SemanticChunker(
                chunk_size=s.chunk_size,
                chunk_overlap=s.chunk_overlap,
                min_chunk_size=s.min_chunk_size,
            )
        return self._chunker

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    async def ingest_file(
        self,
        file_content: bytes,
        filename: str,
        tags: Optional[list[str]] = None,
    ) -> dict:
        """
        Ingest a file from raw bytes.

        Returns:
            dict with document_id, chunk_count, filename.
        """
        document_id = str(uuid4())
        ext = Path(filename).suffix.lower()

        logger.info("Ingesting document: %s (id=%s)", filename, document_id)

        # ── 1. Extract text ────────────────────────────────────────────────
        text = self._extract_text(file_content, ext, filename)
        if not text or not text.strip():
            raise ValueError(f"Could not extract text from {filename}")

        logger.debug("Extracted %d chars from %s", len(text), filename)

        # ── 2. Chunk ───────────────────────────────────────────────────────
        chunker = self._get_chunker()
        chunks = chunker.chunk(
            text=text,
            document_id=document_id,
            metadata={"filename": filename, "tags": tags or []},
        )

        if not chunks:
            raise ValueError(f"No usable chunks extracted from {filename}")

        logger.debug("Produced %d chunks for document %s", len(chunks), document_id)

        # ── 3. Embed ───────────────────────────────────────────────────────
        embedder = get_embedder()
        texts = [c.text for c in chunks]
        embeddings = embedder.embed(texts)

        # ── 4. Index ───────────────────────────────────────────────────────
        vector_store = get_vector_store()
        bm25_index = get_bm25_index()

        chunk_ids = [c.chunk_id for c in chunks]
        metadatas = [c.metadata for c in chunks]

        vector_store.add_batch(
            chunk_ids=chunk_ids,
            embeddings=embeddings,
            texts=texts,
            document_id=document_id,
            metadatas=metadatas,
        )

        bm25_index.add_batch(
            chunk_ids=chunk_ids,
            texts=texts,
            document_id=document_id,
        )

        # ── 5. Persist indexes ─────────────────────────────────────────────
        vector_store.save()
        bm25_index.save()

        logger.info(
            "Ingestion complete: doc=%s, chunks=%d", document_id, len(chunks)
        )

        return {
            "document_id": document_id,
            "filename": filename,
            "chunk_count": len(chunks),
            "char_count": len(text),
        }

    async def ingest_text(
        self,
        text: str,
        title: str = "manual_input",
        tags: Optional[list[str]] = None,
    ) -> dict:
        """Ingest raw text directly (no file parsing required)."""
        fake_content = text.encode("utf-8")
        return await self.ingest_file(fake_content, f"{title}.txt", tags=tags)

    # ─────────────────────────────────────────────────────────────────────────
    # Text extraction
    # ─────────────────────────────────────────────────────────────────────────

    def _extract_text(self, content: bytes, ext: str, filename: str) -> str:
        """Dispatch to the appropriate text extractor based on file extension."""
        if ext == ".pdf":
            return self._extract_pdf(content)
        elif ext in (".txt", ".md", ".rst"):
            return content.decode("utf-8", errors="replace")
        elif ext == ".docx":
            return self._extract_docx(content)
        elif ext in (".html", ".htm"):
            return self._extract_html(content)
        else:
            # Try raw UTF-8 decode as a fallback
            logger.warning("Unknown file type %s — attempting raw UTF-8 decode", ext)
            return content.decode("utf-8", errors="replace")

    @staticmethod
    def _extract_pdf(content: bytes) -> str:
        """Extract text from a PDF using pypdf."""
        try:
            from pypdf import PdfReader
            import io
            reader = PdfReader(io.BytesIO(content))
            pages = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
            return "\n\n".join(pages)
        except Exception as exc:
            logger.error("PDF extraction failed: %s", exc)
            raise ValueError(f"PDF extraction failed: {exc}") from exc

    @staticmethod
    def _extract_docx(content: bytes) -> str:
        """Extract text from a DOCX file using python-docx."""
        try:
            from docx import Document
            import io
            doc = Document(io.BytesIO(content))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n\n".join(paragraphs)
        except Exception as exc:
            logger.error("DOCX extraction failed: %s", exc)
            raise ValueError(f"DOCX extraction failed: {exc}") from exc

    @staticmethod
    def _extract_html(content: bytes) -> str:
        """Extract text from HTML by stripping tags."""
        try:
            import re
            text = content.decode("utf-8", errors="replace")
            text = re.sub(r"<[^>]+>", " ", text)
            text = re.sub(r"\s+", " ", text)
            return text.strip()
        except Exception as exc:
            logger.error("HTML extraction failed: %s", exc)
            return content.decode("utf-8", errors="replace")


# ── Global singleton ──────────────────────────────────────────────────────────

_pipeline: IngestionPipeline | None = None


def get_ingestion_pipeline() -> IngestionPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = IngestionPipeline()
    return _pipeline
