"""
ContextForge RAG — Chat Route
POST /chat — Send a query and receive a RAG-powered response
"""

from __future__ import annotations

import logging
import time
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from backend.models import (
    ChatRequest, ChatResponse, RetrievedChunk, AgentTrace,
    AgentStatus, GuardrailResult, ContextSnapshot,
)
from agents.orchestrator import get_orchestrator
from guardrails.input_validator import get_input_validator
from observability.metrics import get_metrics, RequestMetric

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)


@router.post("", response_model=ChatResponse, summary="Send a query to the RAG system")
async def chat(request: ChatRequest):
    """
    Process a user query through the full agent pipeline:

    1. **Input validation** — sanitise and check for injection
    2. **RetrieverAgent** — hybrid FAISS + BM25 search + reranking
    3. **ContextManagerAgent** — MCP assembly, history loading, compression
    4. **ResponseGeneratorAgent** — Gemini LLM call
    5. **ValidatorAgent** — grounding check + confidence scoring

    Returns the grounded answer with full pipeline trace and metrics.
    """
    t_start = time.perf_counter()

    # ── Ensure session ID ──────────────────────────────────────────────────
    session_id = request.session_id or str(uuid4())

    # ── Input validation (guardrail) ───────────────────────────────────────
    validator = get_input_validator()
    clean_query, issues = validator.validate(request.query)

    if "prompt_injection_detected" in issues:
        raise HTTPException(
            status_code=400,
            detail="Input rejected: potential prompt injection detected.",
        )

    if "empty_query" in issues or "query_too_short" in issues:
        raise HTTPException(
            status_code=400,
            detail="Query is too short or empty.",
        )

    # ── Run agent pipeline ────────────────────────────────────────────────
    orchestrator = get_orchestrator()
    try:
        result = await orchestrator.run(query=clean_query, session_id=session_id)
    except Exception as exc:
        logger.error("Pipeline error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Pipeline error: {exc}")

    if not result.success and not result.answer:
        raise HTTPException(
            status_code=500,
            detail=result.error or "Pipeline failed without a specific error.",
        )

    latency_ms = (time.perf_counter() - t_start) * 1000

    # ── Build typed response objects ──────────────────────────────────────
    retrieved_chunks = [
        RetrievedChunk(
            chunk_id=c.get("chunk_id", ""),
            document_id=c.get("document_id", ""),
            text=c.get("text", ""),
            semantic_score=c.get("semantic_score", 0.0),
            bm25_score=c.get("bm25_score", 0.0),
            final_score=c.get("final_score", 0.0),
            rerank_score=c.get("rerank_score"),
            metadata=c.get("metadata", {}),
        )
        for c in result.retrieved_chunks
    ]

    agent_traces = [
        AgentTrace(
            agent_name=t["agent_name"],
            status=AgentStatus.COMPLETED if t.get("status") == "completed" else AgentStatus.FAILED,
            started_at=__import__("datetime").datetime.utcnow(),
            duration_ms=t.get("duration_ms"),
            error=t.get("error"),
        )
        for t in result.agent_traces
    ]

    guardrail = GuardrailResult(
        passed=result.guardrail.get("passed", True),
        confidence_score=result.guardrail.get("confidence_score", 0.0),
        grounding_score=result.guardrail.get("grounding_score", 0.0),
        hallucination_risk=result.guardrail.get("hallucination_risk", "low"),
        flags=result.guardrail.get("flags", []),
    )

    snap = result.context_snapshot
    context_snapshot = ContextSnapshot(
        system_tokens=snap.get("system_tokens", 0),
        user_tokens=snap.get("user_tokens", 0),
        retrieved_tokens=snap.get("retrieved_tokens", 0),
        total_tokens=snap.get("total_tokens", 0),
        budget_used_pct=snap.get("budget_used_pct", 0.0),
        compressed=snap.get("compressed", False),
    )

    # ── Record metrics ─────────────────────────────────────────────────────
    get_metrics().record_request(
        RequestMetric(
            latency_ms=latency_ms,
            chunk_count=len(retrieved_chunks),
            confidence_score=guardrail.confidence_score,
            hallucination_risk=guardrail.hallucination_risk,
            budget_used_pct=context_snapshot.budget_used_pct,
            success=result.success,
        )
    )

    return ChatResponse(
        session_id=session_id,
        query=clean_query,
        answer=result.answer,
        retrieved_chunks=retrieved_chunks,
        agent_traces=agent_traces,
        guardrail=guardrail,
        context_snapshot=context_snapshot,
        latency_ms=round(latency_ms, 1),
    )
