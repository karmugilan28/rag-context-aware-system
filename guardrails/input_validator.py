"""
ContextForge RAG — Input Validator (Guardrail Layer)

Validates and sanitises user inputs before they enter the agent pipeline.
"""

from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

# Patterns that indicate prompt injection attempts
_INJECTION_PATTERNS = [
    r"ignore (all )?previous instructions",
    r"disregard (your )?system prompt",
    r"you are now",
    r"act as (a|an|the)",
    r"jailbreak",
    r"<\|.*?\|>",    # special tokens
    r"\[INST\]",     # llama format injection
]

_COMPILED_INJECTIONS = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]


class InputValidator:
    """
    First guardrail: validates and sanitises user inputs.

    Checks:
    - Length limits
    - Prompt injection attempts
    - Character encoding safety
    - Minimum query length
    """

    def __init__(self, max_length: int = 4096) -> None:
        self.max_length = max_length

    def validate(self, query: str) -> tuple[str, list[str]]:
        """
        Validate and sanitise a user query.

        Returns:
            (sanitised_query, list_of_issues)
            If issues list is non-empty, the caller may reject the input.
        """
        issues: list[str] = []

        if not query or not query.strip():
            issues.append("empty_query")
            return "", issues

        # Length check
        if len(query) > self.max_length:
            query = query[: self.max_length]
            issues.append(f"truncated_to_{self.max_length}_chars")
            logger.warning("Input truncated to %d chars", self.max_length)

        # Minimum length
        if len(query.strip()) < 3:
            issues.append("query_too_short")

        # Prompt injection detection
        for pattern in _COMPILED_INJECTIONS:
            if pattern.search(query):
                issues.append("prompt_injection_detected")
                logger.warning("Potential prompt injection: '%s'", query[:100])
                break

        # Basic sanitisation: remove null bytes and control characters
        sanitised = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", query)

        return sanitised.strip(), issues


_validator: InputValidator | None = None


def get_input_validator() -> InputValidator:
    global _validator
    if _validator is None:
        from backend.config import get_settings
        _validator = InputValidator(max_length=get_settings().max_input_length)
    return _validator
