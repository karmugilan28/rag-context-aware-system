"""
ContextForge RAG — Agent Orchestrator

Coordinates the full multi-agent pipeline:
  RetrieverAgent → ContextManagerAgent → ResponseGeneratorAgent → ValidatorAgent

Features:
- Sequential pipeline execution
- Structured error propagation between agents
- Complete trace capture for observability
- Graceful degradation (if retrieval fails, still try to answer)
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from uuid import uuid4

from agents.retriever_agent import RetrieverAgent, RetrieverInput
from agents.context_manager_agent import ContextManagerAgent, ContextManagerInput
from agents.response_generator_agent import ResponseGeneratorAgent, ResponseGeneratorInput
from agents.validator_agent import ValidatorAgent, ValidatorInput

logger = logging.getLogger(__name__)


class PipelineResult:
    """Structured result from the full agent pipeline."""

    def __init__(self) -> None:
        self.request_id: str = str(uuid4())
        self.answer: str = ""
        self.retrieved_chunks: list[dict] = []
        self.agent_traces: list[dict] = []
        self.guardrail: dict = {}
        self.context_snapshot: dict = {}
        self.total_latency_ms: float = 0.0
        self.success: bool = False
        self.error: str = ""


class AgentOrchestrator:
    """
    Orchestrates the four-agent pipeline with full error handling.

    Pipeline stages:
    1. RetrieverAgent     — hybrid search + rerank
    2. ContextManagerAgent — MCP assembly + compression
    3. ResponseGeneratorAgent — LLM call
    4. ValidatorAgent     — grounding + confidence scoring
    """

    def __init__(self) -> None:
        self._retriever = RetrieverAgent()
        self._context_mgr = ContextManagerAgent()
        self._generator = ResponseGeneratorAgent()
        self._validator = ValidatorAgent()

    async def run(self, query: str, session_id: str) -> PipelineResult:
        """
        Execute the full agent pipeline for a user query.

        Args:
            query:      The user's question.
            session_id: Conversation session identifier.

        Returns:
            PipelineResult with answer, traces, and metadata.
        """
        result = PipelineResult()
        result.request_id = str(uuid4())
        pipeline_start = time.perf_counter()

        logger.info(
            "=== Pipeline start [%s] session=%s ===",
            result.request_id,
            session_id,
        )

        # ── Stage 1: Retrieval ────────────────────────────────────────────────
        retriever_input = RetrieverInput(
            request_id=result.request_id,
            query=query,
            session_id=session_id,
        )
        retriever_output = await self._retriever.run(retriever_input)
        result.agent_traces.append(self._build_trace("retriever_agent", retriever_output))
        result.retrieved_chunks = retriever_output.chunks if retriever_output.success else []

        if not retriever_output.success:
            logger.warning(
                "Retrieval failed: %s — continuing with empty context",
                retriever_output.error,
            )

        # ── Stage 2: Context Assembly ─────────────────────────────────────────
        ctx_input = ContextManagerInput(
            request_id=result.request_id,
            query=query,
            session_id=session_id,
            retrieved_chunks=result.retrieved_chunks,
        )
        ctx_output = await self._context_mgr.run(ctx_input)
        result.agent_traces.append(self._build_trace("context_manager_agent", ctx_output))
        result.context_snapshot = ctx_output.context_snapshot if ctx_output.success else {}

        if not ctx_output.success:
            result.error = f"Context assembly failed: {ctx_output.error}"
            result.total_latency_ms = (time.perf_counter() - pipeline_start) * 1000
            return result

        # ── Stage 3: Response Generation ──────────────────────────────────────
        gen_input = ResponseGeneratorInput(
            request_id=result.request_id,
            prompt_string=ctx_output.prompt_string,
            query=query,
            session_id=session_id,
        )
        gen_output = await self._generator.run(gen_input)
        result.agent_traces.append(self._build_trace("response_generator_agent", gen_output))

        if not gen_output.success:
            result.error = f"Response generation failed: {gen_output.error}"
            result.total_latency_ms = (time.perf_counter() - pipeline_start) * 1000
            return result

        # ── Stage 4: Validation ───────────────────────────────────────────────
        val_input = ValidatorInput(
            request_id=result.request_id,
            answer=gen_output.answer,
            query=query,
            retrieved_chunks=result.retrieved_chunks,
        )
        val_output = await self._validator.run(val_input)
        result.agent_traces.append(self._build_trace("validator_agent", val_output))

        result.guardrail = {
            "passed": val_output.passed,
            "confidence_score": val_output.confidence_score,
            "grounding_score": val_output.grounding_score,
            "hallucination_risk": val_output.hallucination_risk,
            "flags": val_output.flags,
        }

        # Use filtered answer
        result.answer = val_output.filtered_answer or gen_output.answer

        # ── Persist conversation turn ──────────────────────────────────────────
        try:
            from context_manager.memory import get_memory
            memory = get_memory()
            await memory.add_turn(session_id, query, result.answer)
        except Exception as exc:
            logger.warning("Failed to persist conversation turn: %s", exc)

        result.total_latency_ms = (time.perf_counter() - pipeline_start) * 1000
        result.success = True

        logger.info(
            "=== Pipeline complete [%s] %.1fms confidence=%.2f ===",
            result.request_id,
            result.total_latency_ms,
            val_output.confidence_score,
        )

        return result

    @staticmethod
    def _build_trace(agent_name: str, output) -> dict:
        """Serialise an AgentOutput into a trace dict."""
        return {
            "agent_name": agent_name,
            "status": "completed" if output.success else "failed",
            "duration_ms": output.duration_ms,
            "error": output.error if not output.success else None,
        }


# ── Global singleton ──────────────────────────────────────────────────────────

_orchestrator: AgentOrchestrator | None = None


def get_orchestrator() -> AgentOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = AgentOrchestrator()
    return _orchestrator
