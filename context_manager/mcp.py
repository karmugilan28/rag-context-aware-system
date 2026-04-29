"""
ContextForge RAG — Model Context Protocol (MCP)

Defines the structured context object passed between agents.
Separates concerns into distinct context layers:
  - System context: instructions + persona
  - User context:   conversation history summary
  - Retrieved context: RAG chunks
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional
from uuid import uuid4


@dataclass
class ContextLayer:
    """A single named layer of context with token tracking."""

    name: str
    content: str
    token_count: int = 0
    priority: int = 0    # Higher priority layers survive compression first
    compressed: bool = False
    source: str = ""     # Where this context came from

    def __post_init__(self) -> None:
        if self.token_count == 0 and self.content:
            # Rough estimate: 4 chars ≈ 1 token
            self.token_count = max(1, len(self.content) // 4)


@dataclass
class MCPContext:
    """
    Model Context Protocol — Structured context container.

    Layers (in priority order, highest survives compression last):
      1. system_context    — Core instructions and persona (never compressed)
      2. retrieved_context — RAG chunks (compressed if budget tight)
      3. user_context      — Conversation history (compressed first)

    This strict separation prevents the fragmentation problem where
    retrieved chunks overwrite conversation context or vice versa.
    """

    request_id: str = field(default_factory=lambda: str(uuid4()))
    session_id: str = ""
    query: str = ""
    timestamp: datetime = field(default_factory=datetime.utcnow)

    # ── Context layers ────────────────────────────────────────────────────────
    system_context: ContextLayer = field(
        default_factory=lambda: ContextLayer(
            name="system",
            content="",
            priority=100,
            source="system",
        )
    )
    user_context: ContextLayer = field(
        default_factory=lambda: ContextLayer(
            name="user_history",
            content="",
            priority=50,
            source="memory",
        )
    )
    retrieved_context: ContextLayer = field(
        default_factory=lambda: ContextLayer(
            name="retrieved_docs",
            content="",
            priority=80,
            source="rag",
        )
    )

    # ── Metadata ──────────────────────────────────────────────────────────────
    retrieved_chunks: list[dict] = field(default_factory=list)
    total_tokens: int = 0
    budget_limit: int = 6000
    compressed: bool = False

    def compute_total_tokens(self) -> int:
        """Recompute the total token count across all layers."""
        self.total_tokens = (
            self.system_context.token_count
            + self.user_context.token_count
            + self.retrieved_context.token_count
        )
        return self.total_tokens

    def budget_used_pct(self) -> float:
        """Return fraction of token budget consumed."""
        if self.budget_limit == 0:
            return 1.0
        return self.compute_total_tokens() / self.budget_limit

    def to_prompt_string(self) -> str:
        """
        Assemble all context layers into a single prompt string.

        The ordering ensures retrieved context is closest to the query
        for maximum attention from the LLM.
        """
        parts = []

        if self.system_context.content:
            parts.append(
                f"## System Instructions\n{self.system_context.content}"
            )

        if self.user_context.content:
            parts.append(
                f"## Conversation History\n{self.user_context.content}"
            )

        if self.retrieved_context.content:
            parts.append(
                f"## Retrieved Context\n{self.retrieved_context.content}"
            )

        parts.append(f"## Current Query\n{self.query}")

        return "\n\n---\n\n".join(parts)

    def snapshot(self) -> dict:
        """Return a serialisable snapshot for observability."""
        return {
            "system_tokens": self.system_context.token_count,
            "user_tokens": self.user_context.token_count,
            "retrieved_tokens": self.retrieved_context.token_count,
            "total_tokens": self.compute_total_tokens(),
            "budget_used_pct": self.budget_used_pct(),
            "compressed": self.compressed,
        }
