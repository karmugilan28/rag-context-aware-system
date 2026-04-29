"""
ContextForge RAG — BM25 Keyword Index

Provides sparse keyword-based retrieval (TF-IDF variant) using rank-bm25.
Used alongside FAISS for hybrid search — semantic + keyword scores are fused
via Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

import logging
import pickle
import re
import string
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _tokenise(text: str) -> list[str]:
    """Simple whitespace + punctuation tokeniser with lowercasing."""
    text = text.lower()
    text = re.sub(r"[" + re.escape(string.punctuation) + r"]", " ", text)
    return [t for t in text.split() if len(t) > 1]


class BM25Index:
    """
    In-memory BM25 index over document chunks.

    Supports incremental document addition and score-based retrieval.
    """

    def __init__(self, index_path: str, index_name: str = "bm25") -> None:
        try:
            from rank_bm25 import BM25Okapi
            self._BM25Okapi = BM25Okapi
        except ImportError as exc:
            raise ImportError("rank-bm25 is required: pip install rank-bm25") from exc

        self._index_path = Path(index_path)
        self._index_path.mkdir(parents=True, exist_ok=True)
        self._index_name = index_name

        # Parallel arrays: index i corresponds to the same chunk
        self._chunk_ids: list[str] = []
        self._texts: list[str] = []
        self._document_ids: list[str] = []
        self._tokenised: list[list[str]] = []

        self._bm25 = None   # rebuilt on demand

        self._load()

    # ─────────────────────────────────────────────────────────────────────────
    # Write operations
    # ─────────────────────────────────────────────────────────────────────────

    def add_batch(
        self,
        chunk_ids: list[str],
        texts: list[str],
        document_id: str,
    ) -> None:
        """Add a batch of chunks and rebuild the BM25 index."""
        existing = set(self._chunk_ids)
        for cid, text in zip(chunk_ids, texts):
            if cid not in existing:
                self._chunk_ids.append(cid)
                self._texts.append(text)
                self._document_ids.append(document_id)
                self._tokenised.append(_tokenise(text))

        self._rebuild()
        logger.debug(
            "BM25 index updated: total=%d chunks", len(self._chunk_ids)
        )

    def delete_document(self, document_id: str) -> int:
        """Remove all chunks for a document and rebuild the index."""
        keep = [
            (cid, txt, did, tok)
            for cid, txt, did, tok in zip(
                self._chunk_ids, self._texts, self._document_ids, self._tokenised
            )
            if did != document_id
        ]
        removed = len(self._chunk_ids) - len(keep)
        if keep:
            self._chunk_ids, self._texts, self._document_ids, self._tokenised = (
                list(x) for x in zip(*keep)
            )
        else:
            self._chunk_ids, self._texts, self._document_ids, self._tokenised = (
                [], [], [], []
            )
        self._rebuild()
        return removed

    # ─────────────────────────────────────────────────────────────────────────
    # Read operations
    # ─────────────────────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        Return top_k chunks ranked by BM25 score.

        Returns a list of dicts with keys: chunk_id, text, document_id, score.
        """
        if self._bm25 is None or not self._chunk_ids:
            return []

        query_tokens = _tokenise(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)

        # Pair scores with indices and sort descending
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in ranked[:top_k]:
            if score <= 0:
                break
            results.append(
                {
                    "chunk_id": self._chunk_ids[idx],
                    "text": self._texts[idx],
                    "document_id": self._document_ids[idx],
                    "score": float(score),
                }
            )
        return results

    @property
    def total_chunks(self) -> int:
        return len(self._chunk_ids)

    # ─────────────────────────────────────────────────────────────────────────
    # Internal
    # ─────────────────────────────────────────────────────────────────────────

    def _rebuild(self) -> None:
        """Rebuild the BM25 model from all tokenised documents."""
        if self._tokenised:
            self._bm25 = self._BM25Okapi(self._tokenised)
        else:
            self._bm25 = None

    def save(self) -> None:
        """Persist the BM25 index to disk."""
        file = self._index_path / f"{self._index_name}.pkl"
        with open(file, "wb") as f:
            pickle.dump(
                {
                    "chunk_ids": self._chunk_ids,
                    "texts": self._texts,
                    "document_ids": self._document_ids,
                    "tokenised": self._tokenised,
                },
                f,
            )
        logger.info("Saved BM25 index (%d chunks) to %s", len(self._chunk_ids), file)

    def _load(self) -> None:
        """Load a persisted BM25 index from disk."""
        file = self._index_path / f"{self._index_name}.pkl"
        if file.exists():
            try:
                with open(file, "rb") as f:
                    data = pickle.load(f)
                self._chunk_ids = data["chunk_ids"]
                self._texts = data["texts"]
                self._document_ids = data["document_ids"]
                self._tokenised = data["tokenised"]
                self._rebuild()
                logger.info("Loaded BM25 index: %d chunks from %s", len(self._chunk_ids), file)
            except Exception as exc:
                logger.warning("Could not load BM25 index: %s — starting fresh", exc)


# ── Global singleton ──────────────────────────────────────────────────────────

_bm25_index: BM25Index | None = None


def get_bm25_index() -> BM25Index:
    """Return the singleton BM25 index."""
    global _bm25_index
    if _bm25_index is None:
        from backend.config import get_settings
        settings = get_settings()
        _bm25_index = BM25Index(
            index_path=settings.faiss_index_path,
            index_name="bm25",
        )
    return _bm25_index
