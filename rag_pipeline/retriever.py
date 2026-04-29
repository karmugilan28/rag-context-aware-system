"""
ContextForge RAG — Hybrid Retriever

Combines semantic (FAISS) + keyword (BM25) search using Reciprocal Rank
Fusion (RRF), then re-ranks with a cross-encoder for maximum precision.

Pipeline:
  Query → [FAISS top-k] + [BM25 top-k]
         → RRF score fusion
         → Cross-encoder re-ranking
         → Relevance threshold filter
         → Top-k final results
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RetrievedResult:
    chunk_id: str
    document_id: str
    text: str
    semantic_score: float
    bm25_score: float
    rrf_score: float
    rerank_score: Optional[float]
    final_score: float
    metadata: dict


class HybridRetriever:
    """
    Implements the full hybrid retrieval + reranking pipeline.

    Solves:
    - Missing relevant chunks: BM25 catches exact-match queries that
      semantic search misses.
    - Poor retrieval quality: cross-encoder reranking dramatically
      improves precision after the first-stage recall.
    - Context fragmentation: top-k final selection ensures the most
      relevant, non-redundant context is passed to the LLM.
    """

    def __init__(
        self,
        top_k_retrieval: int = 10,
        top_k_rerank: int = 4,
        hybrid_alpha: float = 0.7,
        relevance_threshold: float = 0.30,
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.top_k_retrieval = top_k_retrieval
        self.top_k_rerank = top_k_rerank
        self.hybrid_alpha = hybrid_alpha          # weight for semantic score
        self.relevance_threshold = relevance_threshold
        self._reranker = None
        self._reranker_model = reranker_model

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        query_embedding: np.ndarray,
        vector_store,
        bm25_index,
    ) -> list[RetrievedResult]:
        """
        Retrieve and rank chunks for a given query.

        Args:
            query:           Raw query string (for BM25 + reranker).
            query_embedding: Pre-computed query embedding (for FAISS).
            vector_store:    FAISSVectorStore instance.
            bm25_index:      BM25Index instance.

        Returns:
            Ordered list of RetrievedResult, best match first.
        """
        t0 = time.perf_counter()

        # ── Stage 1: First-pass retrieval ─────────────────────────────────
        semantic_hits = vector_store.search(query_embedding, self.top_k_retrieval)
        keyword_hits = bm25_index.search(query, self.top_k_retrieval)

        logger.debug(
            "First-pass: %d semantic hits, %d keyword hits",
            len(semantic_hits),
            len(keyword_hits),
        )

        # ── Stage 2: RRF score fusion ──────────────────────────────────────
        candidates = self._reciprocal_rank_fusion(semantic_hits, keyword_hits)

        if not candidates:
            return []

        # ── Stage 3: Cross-encoder reranking ──────────────────────────────
        reranked = self._rerank(query, candidates)

        # ── Stage 4: Relevance threshold filter ───────────────────────────
        filtered = [r for r in reranked if r.final_score >= self.relevance_threshold]

        # Take top-k final
        final = filtered[: self.top_k_rerank]

        elapsed = (time.perf_counter() - t0) * 1000
        logger.info(
            "Retrieval complete: %d candidates → %d final [%.1fms]",
            len(candidates),
            len(final),
            elapsed,
        )
        return final

    # ─────────────────────────────────────────────────────────────────────────
    # Internal
    # ─────────────────────────────────────────────────────────────────────────

    def _reciprocal_rank_fusion(
        self,
        semantic_hits: list[dict],
        keyword_hits: list[dict],
        k: int = 60,
    ) -> list[dict]:
        """
        Fuse semantic and keyword results using Reciprocal Rank Fusion.

        RRF(d) = Σ_r  1 / (k + rank_r(d))

        We weight semantic results by hybrid_alpha and keyword by (1-alpha).
        """
        # Build rank dictionaries
        sem_ranks: dict[str, int] = {
            hit["chunk_id"]: i + 1 for i, hit in enumerate(semantic_hits)
        }
        kw_ranks: dict[str, int] = {
            hit["chunk_id"]: i + 1 for i, hit in enumerate(keyword_hits)
        }

        # Raw scores for record keeping
        sem_scores: dict[str, float] = {
            hit["chunk_id"]: hit["score"] for hit in semantic_hits
        }
        kw_scores: dict[str, float] = {
            hit["chunk_id"]: hit["score"] for hit in keyword_hits
        }

        # Union of all chunk IDs
        all_ids = set(sem_ranks) | set(kw_ranks)

        # Build candidate metadata lookup
        meta: dict[str, dict] = {}
        for hit in semantic_hits + keyword_hits:
            meta[hit["chunk_id"]] = hit

        candidates = []
        for cid in all_ids:
            sem_rrf = self.hybrid_alpha / (k + sem_ranks.get(cid, len(semantic_hits) + k + 1))
            kw_rrf = (1 - self.hybrid_alpha) / (k + kw_ranks.get(cid, len(keyword_hits) + k + 1))
            rrf_score = sem_rrf + kw_rrf

            chunk_meta = meta.get(cid, {})
            candidates.append(
                {
                    "chunk_id": cid,
                    "text": chunk_meta.get("text", ""),
                    "document_id": chunk_meta.get("document_id", ""),
                    "metadata": chunk_meta.get("metadata", {}),
                    "semantic_score": sem_scores.get(cid, 0.0),
                    "bm25_score": kw_scores.get(cid, 0.0),
                    "rrf_score": rrf_score,
                }
            )

        candidates.sort(key=lambda x: x["rrf_score"], reverse=True)
        return candidates[: self.top_k_retrieval]

    def _rerank(self, query: str, candidates: list[dict]) -> list[RetrievedResult]:
        """
        Apply a cross-encoder reranker for precision improvement.

        Falls back to RRF score ordering if the reranker is unavailable.
        """
        reranker = self._get_reranker()
        texts = [c["text"] for c in candidates]

        rerank_scores: list[Optional[float]] = [None] * len(candidates)

        if reranker is not None:
            try:
                pairs = [(query, text) for text in texts]
                scores = reranker.predict(pairs)
                rerank_scores = [float(s) for s in scores]
            except Exception as exc:
                logger.warning("Reranker failed (%s) — using RRF scores", exc)

        results = []
        for i, cand in enumerate(candidates):
            rr_score = rerank_scores[i]
            # If reranker is available, use its score (normalised) as final score
            if rr_score is not None:
                # cross-encoder scores can be large positives/negatives; sigmoid normalise
                import math
                final = 1 / (1 + math.exp(-rr_score))
            else:
                # Fall back to RRF score, mapped to [0, 1] range
                final = min(1.0, cand["rrf_score"] * 60)

            results.append(
                RetrievedResult(
                    chunk_id=cand["chunk_id"],
                    document_id=cand["document_id"],
                    text=cand["text"],
                    semantic_score=cand["semantic_score"],
                    bm25_score=cand["bm25_score"],
                    rrf_score=cand["rrf_score"],
                    rerank_score=rr_score,
                    final_score=final,
                    metadata=cand["metadata"],
                )
            )

        results.sort(key=lambda r: r.final_score, reverse=True)
        return results

    def _get_reranker(self):
        """Lazy-load cross-encoder reranker (only attempt once)."""
        if self._reranker is False:
            return None  # Already tried and failed
        if self._reranker is not None:
            return self._reranker

        try:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self._reranker_model)
            logger.info("Cross-encoder reranker loaded: %s", self._reranker_model)
        except Exception as exc:
            logger.warning(
                "Could not load cross-encoder (%s) — reranking disabled", exc
            )
            self._reranker = False
            return None

        return self._reranker


# ── Global singleton ──────────────────────────────────────────────────────────

_retriever: HybridRetriever | None = None


def get_retriever() -> HybridRetriever:
    """Return the singleton HybridRetriever."""
    global _retriever
    if _retriever is None:
        from backend.config import get_settings
        s = get_settings()
        _retriever = HybridRetriever(
            top_k_retrieval=s.top_k_retrieval,
            top_k_rerank=s.top_k_rerank,
            hybrid_alpha=s.hybrid_alpha,
            relevance_threshold=s.relevance_threshold,
        )
    return _retriever
