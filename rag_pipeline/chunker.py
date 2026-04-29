"""
ContextForge RAG — Semantic + Sliding-Window Chunker

Solves context fragmentation at ingestion time by:
1. Respecting sentence boundaries (semantic chunking via NLTK)
2. Adding overlapping windows so no cross-chunk context is lost
3. Filtering out noise chunks below the minimum size
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

# ── NLTK bootstrap ───────────────────────────────────────────────────────────
try:
    import nltk
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    import nltk
    nltk.download("punkt_tab", quiet=True)
    nltk.download("punkt", quiet=True)

import nltk
sent_tokenize = nltk.sent_tokenize


@dataclass
class Chunk:
    """A single text chunk with provenance metadata."""

    chunk_id: str = field(default_factory=lambda: str(uuid4()))
    document_id: str = ""
    text: str = ""
    start_char: int = 0
    end_char: int = 0
    chunk_index: int = 0
    metadata: dict = field(default_factory=dict)

    def token_estimate(self) -> int:
        """Rough token count: ~4 chars per token."""
        return max(1, len(self.text) // 4)

    def __repr__(self) -> str:
        return (
            f"Chunk(idx={self.chunk_index}, "
            f"chars={self.start_char}-{self.end_char}, "
            f"tokens≈{self.token_estimate()})"
        )


class SemanticChunker:
    """
    Two-phase chunking strategy:

    Phase 1 — Semantic: group sentences into chunks that respect
               natural semantic boundaries (sentence endings).

    Phase 2 — Sliding window: add overlapping context from neighbouring
               chunks so retrieval doesn't miss cross-boundary information.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        min_chunk_size: int = 100,
    ) -> None:
        self.chunk_size = chunk_size          # target size in tokens (approx)
        self.chunk_overlap = chunk_overlap    # overlap in tokens (approx)
        self.min_chunk_size = min_chunk_size  # discard chunks smaller than this

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def chunk(self, text: str, document_id: str, metadata: Optional[dict] = None) -> list[Chunk]:
        """
        Chunk a document text into semantically coherent overlapping windows.

        Args:
            text:        Raw document text.
            document_id: Source document identifier.
            metadata:    Extra key/value pairs to attach to every chunk.

        Returns:
            List of Chunk objects, ordered as they appear in the document.
        """
        if not text or not text.strip():
            return []

        text = self._preprocess(text)
        sentences = self._split_sentences(text)

        if not sentences:
            return []

        # Phase 1: group sentences into semantic windows
        raw_chunks = self._group_into_chunks(sentences)

        # Phase 2: add sliding-window overlap
        windowed_chunks = self._apply_overlap(raw_chunks)

        # Build Chunk objects with character offsets
        chunks = self._build_chunk_objects(
            windowed_chunks, document_id, metadata or {}
        )

        logger.debug(
            "Chunked document %s: %d sentences → %d chunks",
            document_id,
            len(sentences),
            len(chunks),
        )
        return chunks

    # ─────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _preprocess(text: str) -> str:
        """Normalise whitespace and remove control characters."""
        text = re.sub(r"\r\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"[^\S\n]+\n", "\n", text)
        return text.strip()

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split on sentence boundaries using NLTK punkt tokeniser."""
        sentences = sent_tokenize(text)
        # Further split on paragraph breaks to preserve structure
        result: list[str] = []
        for sent in sentences:
            if "\n\n" in sent:
                parts = [p.strip() for p in sent.split("\n\n") if p.strip()]
                result.extend(parts)
            else:
                if sent.strip():
                    result.append(sent.strip())
        return result

    def _group_into_chunks(self, sentences: list[str]) -> list[str]:
        """
        Greedily accumulate sentences into chunks that stay within
        `chunk_size` tokens.  When adding the next sentence would overflow,
        start a new chunk.
        """
        chunks: list[str] = []
        current_parts: list[str] = []
        current_tokens = 0

        for sentence in sentences:
            sent_tokens = max(1, len(sentence) // 4)

            if current_tokens + sent_tokens > self.chunk_size and current_parts:
                chunks.append(" ".join(current_parts))
                current_parts = []
                current_tokens = 0

            current_parts.append(sentence)
            current_tokens += sent_tokens

        if current_parts:
            chunks.append(" ".join(current_parts))

        return chunks

    def _apply_overlap(self, raw_chunks: list[str]) -> list[str]:
        """
        Add a sliding window of `chunk_overlap` tokens from adjacent chunks
        so that no information is siloed within a single chunk boundary.
        """
        if len(raw_chunks) <= 1:
            return raw_chunks

        overlap_chars = self.chunk_overlap * 4  # approximate
        result: list[str] = []

        for i, chunk in enumerate(raw_chunks):
            prefix = ""
            suffix = ""

            if i > 0:
                prev = raw_chunks[i - 1]
                prefix = prev[-overlap_chars:].strip() + " "

            if i < len(raw_chunks) - 1:
                nxt = raw_chunks[i + 1]
                suffix = " " + nxt[:overlap_chars].strip()

            windowed = (prefix + chunk + suffix).strip()
            result.append(windowed)

        return result

    def _build_chunk_objects(
        self, chunks: list[str], document_id: str, metadata: dict
    ) -> list[Chunk]:
        """Build Chunk dataclasses and compute character offsets."""
        result: list[Chunk] = []
        idx = 0
        for i, text in enumerate(chunks):
            # Skip chunks below minimum size
            if len(text) < self.min_chunk_size:
                logger.debug("Skipping undersized chunk %d (%d chars)", i, len(text))
                continue

            chunk = Chunk(
                document_id=document_id,
                text=text,
                start_char=idx,
                end_char=idx + len(text),
                chunk_index=i,
                metadata={**metadata, "chunk_strategy": "semantic+sliding_window"},
            )
            result.append(chunk)
            idx += len(text) + 1

        return result
