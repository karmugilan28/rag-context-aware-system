"""
ContextForge RAG — Metrics & Observability Route
GET /metrics — System performance metrics
GET /metrics/traces — Recent pipeline traces
GET /health — Health check
"""

from __future__ import annotations

import logging
from fastapi import APIRouter

from observability.metrics import get_metrics
from observability.tracer import get_tracer
from rag_pipeline.vector_store import get_vector_store
from rag_pipeline.bm25_index import get_bm25_index

router = APIRouter(tags=["observability"])
logger = logging.getLogger(__name__)


@router.get("/health", summary="Health check")
async def health_check():
    """Check the health of all system components."""
    components: dict[str, str] = {}

    # Vector store
    try:
        vs = get_vector_store()
        components["vector_store"] = f"healthy ({vs.total_chunks} chunks)"
    except Exception as exc:
        components["vector_store"] = f"degraded: {exc}"

    # BM25 index
    try:
        bm25 = get_bm25_index()
        components["bm25_index"] = f"healthy ({bm25.total_chunks} chunks)"
    except Exception as exc:
        components["bm25_index"] = f"degraded: {exc}"

    # Database
    try:
        from backend.database import get_db
        await get_db()
        components["database"] = "healthy"
    except Exception as exc:
        components["database"] = f"degraded: {exc}"

    all_healthy = all("healthy" in v for v in components.values())
    status = "healthy" if all_healthy else "degraded"

    return {
        "status": status,
        "version": "1.0.0",
        "components": components,
    }


@router.get("/metrics", summary="System performance metrics")
async def get_system_metrics():
    """
    Return rolling-window performance metrics:
    - Latency statistics (avg, p95)
    - Retrieval quality (avg chunks, avg relevance)
    - Confidence and hallucination rates
    - Token budget utilisation
    """
    return get_metrics().summary()


@router.get("/metrics/traces", summary="Recent pipeline execution traces")
async def get_traces(n: int = 10):
    """Return the last N pipeline execution traces with per-agent breakdowns."""
    tracer = get_tracer()
    traces = tracer.get_recent_traces(n=min(n, 50))
    return {"traces": traces, "count": len(traces)}
