"""
ContextForge RAG — Token Budget Manager

Enforces token budgets across context layers.  Uses tiktoken for accurate
token counting (falls back to char-based estimate if unavailable).
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

# ── Try tiktoken for accurate counting ───────────────────────────────────────
try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
    def count_tokens(text: str) -> int:
        return len(_enc.encode(text))
except Exception:
    def count_tokens(text: str) -> int:  # type: ignore[misc]
        """Fallback: rough estimate of ~4 chars per token."""
        return max(1, len(text) // 4)


class TokenBudgetManager:
    """
    Manages token allocation across context layers.

    The budget is divided into fixed allocations:
      - system_context:    hard reserved (never reduced)
      - retrieved_context: primary allocation (compressed if tight)
      - user_context:      secondary (compressed first if very tight)
    """

    def __init__(
        self,
        max_tokens: int = 6000,
        system_tokens: int = 500,
        user_tokens: int = 1000,
        retrieved_tokens: int = 4000,
    ) -> None:
        self.max_tokens = max_tokens
        self.system_budget = system_tokens
        self.user_budget = user_tokens
        self.retrieved_budget = retrieved_tokens

    def count(self, text: str) -> int:
        """Count tokens in a string."""
        return count_tokens(text)

    def fit_to_budget(self, text: str, budget: int) -> tuple[str, bool]:
        """
        Truncate `text` to fit within `budget` tokens.

        Returns:
            (fitted_text, was_truncated)
        """
        if not text:
            return text, False

        actual = count_tokens(text)
        if actual <= budget:
            return text, False

        # Binary-search for the right cut point (by characters)
        lo, hi = 0, len(text)
        while lo < hi - 1:
            mid = (lo + hi) // 2
            if count_tokens(text[:mid]) <= budget:
                lo = mid
            else:
                hi = mid

        truncated = text[:lo].rstrip() + "\n\n[...truncated to fit token budget]"
        logger.debug(
            "Truncated text from %d → %d tokens", actual, count_tokens(truncated)
        )
        return truncated, True

    def allocate_retrieved_context(
        self, chunks: list[dict], budget: Optional[int] = None
    ) -> str:
        """
        Fit retrieved chunks into the retrieved context budget.

        Chunks are taken in score order (best first) until budget is reached.
        This solves the "missing context" problem by always fitting the most
        relevant chunks rather than truncating them mid-way.
        """
        budget = budget or self.retrieved_budget
        parts: list[str] = []
        used = 0

        for i, chunk in enumerate(chunks):
            text = chunk.get("text", "")
            source = chunk.get("document_id", "unknown")
            score = chunk.get("final_score", 0.0)

            formatted = (
                f"[Source: {source} | Relevance: {score:.2f}]\n{text}"
            )
            chunk_tokens = count_tokens(formatted)

            if used + chunk_tokens > budget:
                if parts:
                    break  # Don't add a partial chunk — context integrity
                # Edge case: single chunk is too large
                fitted, _ = self.fit_to_budget(formatted, budget)
                parts.append(fitted)
                break

            parts.append(formatted)
            used += chunk_tokens

        return "\n\n---\n\n".join(parts)

    def summarise_if_needed(self, text: str, budget: int) -> tuple[str, bool]:
        """
        If text exceeds budget, truncate it.  Full LLM summarisation is handled
        by the ContextCompressor — this is a lightweight safety net.
        """
        return self.fit_to_budget(text, budget)


def get_token_budget_manager() -> TokenBudgetManager:
    """Return a configured TokenBudgetManager from settings."""
    from backend.config import get_settings
    s = get_settings()
    return TokenBudgetManager(
        max_tokens=s.max_context_tokens,
        system_tokens=s.system_context_tokens,
        user_tokens=s.user_context_tokens,
        retrieved_tokens=s.retrieved_context_tokens,
    )
