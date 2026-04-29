"""
ContextForge RAG — Validator Agent

Responsibilities:
- Check response groundedness (is the answer supported by retrieved context?)
- Detect hallucination risk
- Compute a confidence score
- Flag problematic outputs

This is the final quality gate before the response is sent to the user.
"""

from __future__ import annotations

import logging
import re

from agents.base import BaseAgent, AgentInput, AgentOutput

logger = logging.getLogger(__name__)


# ── I/O Types ─────────────────────────────────────────────────────────────────

class ValidatorInput(AgentInput):
    answer: str
    query: str
    retrieved_chunks: list[dict] = []
    enable_hallucination_detection: bool = True


class ValidatorOutput(AgentOutput):
    passed: bool = True
    confidence_score: float = 1.0
    grounding_score: float = 1.0
    hallucination_risk: str = "low"   # low | medium | high
    flags: list[str] = []
    filtered_answer: str = ""


# ── Agent ─────────────────────────────────────────────────────────────────────

class ValidatorAgent(BaseAgent):
    """
    Validates the generated response against the retrieved context.

    Scoring:
    - Grounding score: overlap between answer and retrieved text
    - Confidence score: combination of grounding + heuristics
    - Hallucination risk: low / medium / high based on confidence
    """

    name = "validator_agent"

    async def _execute(self, input_data: ValidatorInput) -> ValidatorOutput:
        answer = input_data.answer.strip()
        flags: list[str] = []

        if not answer:
            return ValidatorOutput(
                request_id=input_data.request_id,
                passed=False,
                confidence_score=0.0,
                grounding_score=0.0,
                hallucination_risk="high",
                flags=["empty_response"],
                filtered_answer="",
            )

        # ── 1. Grounding check ─────────────────────────────────────────────────
        grounding_score = self._compute_grounding_score(
            answer, input_data.retrieved_chunks
        )

        # ── 2. Heuristic checks ────────────────────────────────────────────────
        heuristic_flags = self._heuristic_checks(answer)
        flags.extend(heuristic_flags)

        # ── 3. Confidence score ────────────────────────────────────────────────
        # Penalise for empty retrieval and heuristic flags
        retrieval_penalty = 0.2 if not input_data.retrieved_chunks else 0.0
        flag_penalty = min(0.3, len(heuristic_flags) * 0.1)
        confidence_score = max(0.0, grounding_score - retrieval_penalty - flag_penalty)

        # ── 4. Hallucination risk classification ───────────────────────────────
        if confidence_score >= 0.6:
            hallucination_risk = "low"
        elif confidence_score >= 0.35:
            hallucination_risk = "medium"
            flags.append("medium_confidence")
        else:
            hallucination_risk = "high"
            flags.append("low_confidence")

        # ── 5. Output filtering ────────────────────────────────────────────────
        filtered_answer = self._filter_output(answer)

        # ── 6. Pass/fail decision ──────────────────────────────────────────────
        from backend.config import get_settings
        min_score = get_settings().min_confidence_score
        passed = confidence_score >= min_score or not input_data.retrieved_chunks

        logger.info(
            "[ValidatorAgent] grounding=%.2f confidence=%.2f risk=%s passed=%s flags=%s",
            grounding_score,
            confidence_score,
            hallucination_risk,
            passed,
            flags,
        )

        return ValidatorOutput(
            request_id=input_data.request_id,
            passed=passed,
            confidence_score=round(confidence_score, 3),
            grounding_score=round(grounding_score, 3),
            hallucination_risk=hallucination_risk,
            flags=flags,
            filtered_answer=filtered_answer,
            success=True,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Grounding
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_grounding_score(
        self, answer: str, chunks: list[dict]
    ) -> float:
        """
        Measure how well the answer is grounded in the retrieved context.

        Method: token-level recall — what fraction of significant answer
        n-grams appear in the retrieved context?
        """
        if not chunks:
            # No context was retrieved — can't measure grounding
            return 0.5   # neutral: we can't confirm or deny

        context_text = " ".join(c.get("text", "") for c in chunks).lower()
        answer_tokens = set(self._tokenise(answer))

        if not answer_tokens:
            return 1.0

        # Filter stopwords for meaningful overlap
        stopwords = {
            "the", "a", "an", "is", "it", "in", "on", "at", "to", "of",
            "and", "or", "but", "for", "with", "that", "this", "are",
            "was", "be", "by", "as", "from", "i", "you", "we", "they",
        }
        sig_tokens = answer_tokens - stopwords
        if not sig_tokens:
            return 0.8  # all stopwords — can't measure

        context_tokens = set(self._tokenise(context_text))
        overlap = sig_tokens & context_tokens
        score = len(overlap) / len(sig_tokens)

        return round(min(1.0, score), 3)

    @staticmethod
    def _tokenise(text: str) -> list[str]:
        return re.findall(r"\b\w{3,}\b", text.lower())

    # ─────────────────────────────────────────────────────────────────────────
    # Heuristics
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _heuristic_checks(answer: str) -> list[str]:
        """Detect common hallucination patterns and red flags."""
        flags: list[str] = []
        lower = answer.lower()

        # Model expressing uncertainty (often fine, but flag for logging)
        uncertainty_phrases = [
            "i'm not sure", "i don't know", "i cannot confirm",
            "i believe", "i think", "possibly", "might be",
            "as of my knowledge cutoff",
        ]
        if any(p in lower for p in uncertainty_phrases):
            flags.append("expresses_uncertainty")

        # Model refusing to answer
        refusal_phrases = [
            "i cannot answer", "i'm unable to", "i don't have access",
            "no information available",
        ]
        if any(p in lower for p in refusal_phrases):
            flags.append("refusal")

        # Very short answer may indicate retrieval failure
        if len(answer.split()) < 10:
            flags.append("very_short_response")

        # Answer references things clearly not in any corpus
        if re.search(r"\b(19\d{2}|20[0-1]\d)\b", answer):
            # Historical dates — not necessarily bad, just flag
            flags.append("contains_historical_date")

        return flags

    # ─────────────────────────────────────────────────────────────────────────
    # Output filtering
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _filter_output(answer: str) -> str:
        """
        Light filtering: remove any LLM-injected prompt leakage or PII patterns.
        """
        # Remove any accidental "## System Instructions" leakage
        answer = re.sub(r"##\s*System Instructions.*?(?=\n\n|\Z)", "", answer, flags=re.DOTALL)

        # Basic PII: redact obvious email-like patterns leaked from context
        answer = re.sub(
            r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
            "[EMAIL REDACTED]",
            answer,
        )

        return answer.strip()
