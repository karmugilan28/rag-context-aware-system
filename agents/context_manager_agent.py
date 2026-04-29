"""
ContextForge RAG — Context Manager Agent

Responsibilities:
- Build the MCPContext from all context layers
- Load conversation history from memory
- Fit retrieved chunks into the token budget
- Compress history if budget is tight
- Assemble the final prompt-ready context
"""

from __future__ import annotations

import logging

from pydantic import BaseModel

from agents.base import BaseAgent, AgentInput, AgentOutput
from context_manager.mcp import MCPContext, ContextLayer
from context_manager.token_budget import get_token_budget_manager
from context_manager.compressor import ContextCompressor
from context_manager.memory import get_memory

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """You are ContextForge, an expert AI assistant with access to a curated knowledge base.

Your core responsibilities:
1. Answer questions accurately using ONLY the retrieved context provided.
2. If the retrieved context doesn't contain the answer, say so clearly — do NOT hallucinate.
3. Cite which source documents support your answer.
4. Maintain consistency with the conversation history.
5. Be concise, precise, and helpful.

Key rules:
- Never make up facts not present in the retrieved context.
- If context is insufficient, ask a clarifying question.
- Use the conversation history to maintain continuity."""


# ── I/O Types ─────────────────────────────────────────────────────────────────

class ContextManagerInput(AgentInput):
    query: str
    session_id: str
    retrieved_chunks: list[dict] = []


class ContextManagerOutput(AgentOutput):
    mcp_context: dict = {}   # Serialised MCPContext snapshot
    prompt_string: str = ""
    context_snapshot: dict = {}
    was_compressed: bool = False


# ── Agent ─────────────────────────────────────────────────────────────────────

class ContextManagerAgent(BaseAgent):
    """
    Builds the fully structured MCPContext for the LLM.

    This agent is the heart of the context fragmentation solution:
    it precisely controls what goes into each context layer, ensuring
    no important information is lost or overwritten.
    """

    name = "context_manager_agent"

    def __init__(self) -> None:
        self._compressor = ContextCompressor()
        self._budget_mgr = get_token_budget_manager()

    async def _execute(self, input_data: ContextManagerInput) -> ContextManagerOutput:
        memory = get_memory()
        budget = self._budget_mgr

        # ── Ensure session exists ─────────────────────────────────────────────
        await memory.ensure_session(input_data.session_id)

        # ── 1. System context (fixed) ──────────────────────────────────────────
        system_layer = ContextLayer(
            name="system",
            content=_SYSTEM_PROMPT,
            priority=100,
            source="system",
        )

        # ── 2. Retrieved context (fit to budget) ───────────────────────────────
        retrieved_text = budget.allocate_retrieved_context(
            input_data.retrieved_chunks,
            budget=budget.retrieved_budget,
        )
        retrieved_layer = ContextLayer(
            name="retrieved_docs",
            content=retrieved_text,
            priority=80,
            source="rag",
        )

        # ── 3. User/conversation history ───────────────────────────────────────
        history_text = await memory.get_history_string(input_data.session_id)

        # Fit history to budget
        history_text, history_truncated = budget.summarise_if_needed(
            history_text, budget.user_budget
        )

        # Compress if approaching global token budget
        mcp = MCPContext(
            request_id=input_data.request_id,
            session_id=input_data.session_id,
            query=input_data.query,
            system_context=system_layer,
            retrieved_context=retrieved_layer,
            user_context=ContextLayer(
                name="user_history",
                content=history_text,
                priority=50,
                source="memory",
            ),
            retrieved_chunks=input_data.retrieved_chunks,
            budget_limit=budget.max_tokens,
        )

        # Compress if budget used > threshold
        was_compressed = False
        if mcp.budget_used_pct() > self._compressor.compression_threshold and history_text:
            compressed_history, was_compressed = await self._compressor.compress_if_needed(
                history_text,
                mcp.budget_used_pct(),
                budget.user_budget,
            )
            if was_compressed:
                mcp.user_context = ContextLayer(
                    name="user_history",
                    content=compressed_history,
                    priority=50,
                    source="memory_compressed",
                    compressed=True,
                )
                mcp.compressed = True

        mcp.compute_total_tokens()

        logger.info(
            "[ContextManagerAgent] Budget: %d/%d tokens (%.0f%%) compressed=%s",
            mcp.total_tokens,
            mcp.budget_limit,
            mcp.budget_used_pct() * 100,
            was_compressed,
        )

        return ContextManagerOutput(
            request_id=input_data.request_id,
            mcp_context=mcp.snapshot(),
            prompt_string=mcp.to_prompt_string(),
            context_snapshot=mcp.snapshot(),
            was_compressed=was_compressed,
            success=True,
        )
