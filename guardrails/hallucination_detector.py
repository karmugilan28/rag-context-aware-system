"""
ContextForge RAG — Hallucination Detector (Guardrail)

Checks whether a generated answer contains claims that cannot be
traced back to the retrieved context documents.
"""

from __future__ import annotations

import re
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class HallucinationReport:
    risk_level: str      # low | medium | high
    score: float         # 0.0 = high risk, 1.0 = fully grounded
    unsupported_claims: list[str]
    details: str


class HallucinationDetector:
    """
    Lightweight hallucination detector based on claim extraction
    and n-gram overlap with retrieved context.

    For production, this can be upgraded to an NLI model (e.g. DeBERTa).
    The current implementation is fast and dependency-free.
    """

    def detect(
        self,
        answer: str,
        retrieved_chunks: list[dict],
    ) -> HallucinationReport:
        """
        Analyse the answer for unsupported claims.

        Args:
            answer:           The generated response text.
            retrieved_chunks: The chunks used to generate the answer.

        Returns:
            HallucinationReport with risk level and details.
        """
        if not retrieved_chunks:
            return HallucinationReport(
                risk_level="medium",
                score=0.5,
                unsupported_claims=[],
                details="No retrieved context to validate against.",
            )

        context_text = " ".join(c.get("text", "") for c in retrieved_chunks).lower()
        context_tokens = set(re.findall(r"\b\w{4,}\b", context_text))

        # Extract factual-looking claims from the answer
        claims = self._extract_claims(answer)

        unsupported: list[str] = []
        for claim in claims:
            claim_tokens = set(re.findall(r"\b\w{4,}\b", claim.lower()))
            if not claim_tokens:
                continue
            overlap = claim_tokens & context_tokens
            support_ratio = len(overlap) / len(claim_tokens)
            if support_ratio < 0.4:   # Less than 40% of claim tokens in context
                unsupported.append(claim)

        # Score: fraction of claims that are supported
        if not claims:
            score = 0.8  # No specific claims — moderate trust
        else:
            supported_count = len(claims) - len(unsupported)
            score = supported_count / len(claims)

        if score >= 0.7:
            risk = "low"
        elif score >= 0.4:
            risk = "medium"
        else:
            risk = "high"

        details = (
            f"Checked {len(claims)} claims. "
            f"{len(unsupported)} unsupported. "
            f"Support ratio: {score:.0%}."
        )

        return HallucinationReport(
            risk_level=risk,
            score=round(score, 3),
            unsupported_claims=unsupported[:5],  # Return top 5 unsupported
            details=details,
        )

    @staticmethod
    def _extract_claims(text: str) -> list[str]:
        """
        Split text into individual claims at sentence boundaries.
        Filter for declarative sentences that make factual assertions.
        """
        sentences = re.split(r"(?<=[.!?])\s+", text)
        claims = []
        for sent in sentences:
            sent = sent.strip()
            if len(sent.split()) >= 5:  # Minimum length for a meaningful claim
                claims.append(sent)
        return claims


_detector: HallucinationDetector | None = None


def get_hallucination_detector() -> HallucinationDetector:
    global _detector
    if _detector is None:
        _detector = HallucinationDetector()
    return _detector
