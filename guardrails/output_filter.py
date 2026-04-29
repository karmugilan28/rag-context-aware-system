"""
ContextForge RAG — Output Filter (Guardrail)

Post-processes LLM responses to:
- Remove PII patterns
- Redact any leaked system prompt fragments
- Enforce safe content policies
"""

from __future__ import annotations

import re
import logging

logger = logging.getLogger(__name__)

# PII patterns to redact
_PII_PATTERNS = [
    (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "[EMAIL]"),
    (r"\b\d{3}[-.\s]?\d{3}[-.\s]?\d{4}\b", "[PHONE]"),
    (r"\b\d{3}-\d{2}-\d{4}\b", "[SSN]"),
    (r"\b(?:\d[ -]?){13,19}\b", "[CARD_NUMBER]"),
    (r"\b[A-Z]{2}\d{6}[A-Z]\b", "[PASSPORT]"),
]

_COMPILED_PII = [(re.compile(p), repl) for p, repl in _PII_PATTERNS]

# System prompt leakage markers to remove
_SYSTEM_LEAKAGE = [
    r"##\s*System Instructions.*?(?=\n\n|\Z)",
    r"\[INST\].*?\[/INST\]",
    r"<\|system\|>.*?<\|end\|>",
]
_COMPILED_LEAKAGE = [re.compile(p, re.DOTALL | re.IGNORECASE) for p in _SYSTEM_LEAKAGE]


class OutputFilter:
    """
    Applies post-processing filters to generated responses.
    """

    def filter(self, text: str) -> tuple[str, list[str]]:
        """
        Apply all output filters.

        Returns:
            (filtered_text, list_of_applied_filters)
        """
        applied: list[str] = []

        # Remove system prompt leakage
        for pattern in _COMPILED_LEAKAGE:
            new_text = pattern.sub("", text)
            if new_text != text:
                applied.append("system_leakage_removed")
                text = new_text

        # Redact PII
        for pattern, replacement in _COMPILED_PII:
            new_text = pattern.sub(replacement, text)
            if new_text != text:
                applied.append(f"pii_redacted:{replacement}")
                text = new_text

        # Clean up extra whitespace from removals
        text = re.sub(r"\n{3,}", "\n\n", text).strip()

        return text, applied


_filter: OutputFilter | None = None


def get_output_filter() -> OutputFilter:
    global _filter
    if _filter is None:
        _filter = OutputFilter()
    return _filter
