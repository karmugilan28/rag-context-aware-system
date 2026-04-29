"""
ContextForge RAG — Document Ingestion Route
POST /ingest — Upload and ingest a document
"""

from __future__ import annotations

import logging
from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from typing import Optional

from backend.models import IngestResponse
from rag_pipeline.ingestion import get_ingestion_pipeline
from backend.database import get_db
from observability.metrics import get_metrics

router = APIRouter(prefix="/ingest", tags=["ingestion"])
logger = logging.getLogger(__name__)

# Supported file types
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".html", ".htm", ".rst"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB


@router.post("", response_model=IngestResponse, summary="Ingest a document")
async def ingest_document(
    file: UploadFile = File(..., description="Document to ingest (PDF, TXT, DOCX, MD)"),
    tags: Optional[str] = Form(default="", description="Comma-separated tags"),
):
    """
    Upload and ingest a document into the RAG knowledge base.

    - Extracts text from PDF, DOCX, TXT, MD, HTML
    - Applies semantic + sliding-window chunking
    - Generates embeddings and indexes in FAISS + BM25
    - Persists index to disk

    Returns document ID and chunk count.
    """
    # ── Validate file ──────────────────────────────────────────────────────
    filename = file.filename or "unknown"
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    content = await file.read()

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File too large ({len(content) / 1e6:.1f}MB). Max: 50MB",
        )

    if not content:
        raise HTTPException(status_code=400, detail="File is empty")

    # ── Parse tags ─────────────────────────────────────────────────────────
    tag_list = [t.strip() for t in (tags or "").split(",") if t.strip()]

    # ── Run ingestion pipeline ─────────────────────────────────────────────
    pipeline = get_ingestion_pipeline()
    try:
        result = await pipeline.ingest_file(
            file_content=content,
            filename=filename,
            tags=tag_list,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.error("Ingestion failed for %s: %s", filename, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")

    # ── Store document metadata ────────────────────────────────────────────
    db = await get_db()
    await db.store_document(
        {
            "document_id": result["document_id"],
            "filename": filename,
            "chunk_count": result["chunk_count"],
            "tags": tag_list,
            "size_bytes": len(content),
        }
    )

    # ── Record metrics ─────────────────────────────────────────────────────
    get_metrics().record_ingestion()

    logger.info(
        "Ingested document '%s' → %d chunks (id=%s)",
        filename,
        result["chunk_count"],
        result["document_id"],
    )

    return IngestResponse(
        success=True,
        document_id=result["document_id"],
        filename=filename,
        chunk_count=result["chunk_count"],
        message=f"Successfully ingested '{filename}' into {result['chunk_count']} chunks.",
    )


@router.get("/documents", summary="List all ingested documents")
async def list_documents():
    """Return a list of all ingested documents and their metadata."""
    db = await get_db()
    docs = await db.list_documents()
    return {"documents": docs, "count": len(docs)}
