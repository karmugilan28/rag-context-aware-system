"""
ContextForge RAG — Confidence Scorer (Guardrail)

Produces a final confidence score for a generated response,
combining grounding score, retrieval quality, and answer length signals.
"""

from __future__ import annotations

import math
import logging

logger = logging.getLogger(__name__)


class ConfidenceScorer:
    """
    Computes a holistic confidence score [0, 1] for generated responses.

    Combines:
    - Retrieval quality (avg final_score of retrieved chunks)
    - Grounding score (from ValidatorAgent)
    - Answer completeness (length relative to query complexity)
    """

    def score(
        self,
        retrieved_chunks: list[dict],
        grounding_score: float,
        answer: str,
        query: str,
    ) -> float:
        """
        Compute an aggregate confidence score.

        Returns:
            float in [0, 1]
        """
        # ── 1. Retrieval quality ───────────────────────────────────────────────
        if retrieved_chunks:
            avg_retrieval = sum(
                c.get("final_score", 0.0) for c in retrieved_chunks
            ) / len(retrieved_chunks)
        else:
            avg_retrieval = 0.3   # Partial confidence without retrieval

        # ── 2. Answer length signal ────────────────────────────────────────────
        query_words = len(query.split())
        answer_words = len(answer.split())

        # Very short answers to complex queries reduce confidence
        if query_words > 10 and answer_words < 20:
            length_factor = 0.7
        elif answer_words < 5:
            length_factor = 0.5
        else:
            length_factor = 1.0

        # ── 3. Weighted combination ────────────────────────────────────────────
        score = (
            0.50 * grounding_score +
            0.35 * avg_retrieval +
            0.15 * length_factor
        )

        return round(max(0.0, min(1.0, score)), 3)


_scorer: ConfidenceScorer | None = None


def get_confidence_scorer() -> ConfidenceScorer:
    global _scorer
    if _scorer is None:
        _scorer = ConfidenceScorer()
    return _scorer
