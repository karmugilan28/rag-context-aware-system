"""
ContextForge RAG — Context Compressor

When the token budget is nearly exhausted, this module summarises
the conversation history using the LLM itself, preserving key facts
while dramatically reducing token count.

This directly solves the "context loss over long conversations" problem.
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# System prompt for summarisation
_SUMMARISE_PROMPT = """You are a precise conversation summariser.
Summarise the following conversation history into a concise paragraph (max 150 words).
Preserve: key facts, user preferences, previously answered questions, and important entities.
Discard: pleasantries, redundant re-statements, and filler text.

Conversation history:
{history}

Concise summary:"""


class ContextCompressor:
    """
    LLM-based context compressor that summarises conversation history
    when the token budget is running low.
    """

    def __init__(self, compression_threshold: float = 0.85) -> None:
        """
        Args:
            compression_threshold: Trigger compression when budget usage
                                   exceeds this fraction (e.g. 0.85 = 85%).
        """
        self.compression_threshold = compression_threshold

    async def compress_if_needed(
        self,
        history_text: str,
        budget_used_pct: float,
        budget_tokens: int,
    ) -> tuple[str, bool]:
        """
        Compress conversation history if we're approaching the token budget.

        Args:
            history_text:    Current conversation history as a string.
            budget_used_pct: Current fraction of token budget consumed.
            budget_tokens:   Max tokens allowed for the user context layer.

        Returns:
            (compressed_text, was_compressed)
        """
        if budget_used_pct < self.compression_threshold:
            return history_text, False

        if not history_text.strip():
            return history_text, False

        logger.info(
            "Budget at %.0f%% — compressing conversation history",
            budget_used_pct * 100,
        )

        summary = await self._summarise(history_text)
        return summary, True

    async def _summarise(self, text: str) -> str:
        """Call the LLM to produce a condensed summary."""
        try:
            from agents.response_generator_agent import _call_llm
            prompt = _SUMMARISE_PROMPT.format(history=text[:8000])  # safety cap
            summary = await _call_llm(prompt)
            logger.debug("Compressed history from %d chars → %d chars", len(text), len(summary))
            return summary
        except Exception as exc:
            logger.warning("LLM summarisation failed (%s) — keeping original", exc)
            # Fallback: keep the most recent portion
            lines = text.strip().split("\n")
            keep = lines[-40:]  # keep last 40 lines
            return "\n".join(keep) + "\n\n[Earlier history was truncated]"
