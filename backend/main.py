"""
ContextForge RAG — FastAPI Application Entrypoint

Sets up:
- CORS middleware
- Logging
- Route mounting
- Application lifecycle (index loading)
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.config import get_settings
from observability.logger import configure_logging

settings = get_settings()

# ── Configure logging before anything else ────────────────────────────────────
configure_logging(level=settings.log_level, fmt=settings.log_format)
logger = logging.getLogger(__name__)


# ── Lifespan: initialise heavy resources on startup ───────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise all singletons on startup; save indexes on shutdown."""
    logger.info("ContextForge starting up...")

    # Warm up database
    from backend.database import get_db
    await get_db()

    # Warm up embedding model (loads weights into memory)
    from rag_pipeline.embedder import get_embedder
    get_embedder()

    # Warm up vector store (loads FAISS index from disk)
    from rag_pipeline.vector_store import get_vector_store
    vs = get_vector_store()
    logger.info("FAISS index ready: %d chunks", vs.total_chunks)

    # Warm up BM25 index
    from rag_pipeline.bm25_index import get_bm25_index
    bm25 = get_bm25_index()
    logger.info("BM25 index ready: %d chunks", bm25.total_chunks)

    logger.info("ContextForge is ready!")
    yield

    # ── Shutdown ──────────────────────────────────────────────────────────
    logger.info("ContextForge shutting down — saving indexes...")
    try:
        get_vector_store().save()
        get_bm25_index().save()
    except Exception as exc:
        logger.warning("Error saving indexes on shutdown: %s", exc)
    logger.info("Shutdown complete.")


# ── FastAPI App ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="ContextForge RAG API",
    description=(
        "Production-grade Retrieval-Augmented Generation system that solves "
        "context fragmentation using hybrid search, multi-agent orchestration, "
        "and structured context management (MCP)."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Mount routes ──────────────────────────────────────────────────────────────
from backend.routes.ingest import router as ingest_router
from backend.routes.chat import router as chat_router
from backend.routes.context import router as context_router
from backend.routes.metrics import router as metrics_router

app.include_router(ingest_router)
app.include_router(chat_router)
app.include_router(context_router)
app.include_router(metrics_router)


@app.get("/", tags=["root"])
async def root():
    """API root — returns basic system info."""
    from rag_pipeline.vector_store import get_vector_store
    vs = get_vector_store()
    return {
        "name": "ContextForge RAG API",
        "version": "1.0.0",
        "status": "running",
        "indexed_chunks": vs.total_chunks,
        "docs": "/docs",
    }


# ── Dev server entrypoint ─────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
