"""
ContextForge RAG — Retriever Agent

Responsibilities:
- Accept a user query
- Generate a query embedding
- Run hybrid search (FAISS + BM25 + RRF)
- Apply cross-encoder reranking
- Return the final ranked chunks with scores
"""

from __future__ import annotations

import logging
from typing import Optional

from pydantic import BaseModel

from agents.base import BaseAgent, AgentInput, AgentOutput
from rag_pipeline.embedder import get_embedder
from rag_pipeline.vector_store import get_vector_store
from rag_pipeline.bm25_index import get_bm25_index
from rag_pipeline.retriever import get_retriever, RetrievedResult

logger = logging.getLogger(__name__)


# ── I/O Types ─────────────────────────────────────────────────────────────────

class RetrieverInput(AgentInput):
    query: str
    session_id: str = ""


class RetrieverOutput(AgentOutput):
    chunks: list[dict] = []
    query_embedding_dim: int = 0
    total_candidates: int = 0


# ── Agent ─────────────────────────────────────────────────────────────────────

class RetrieverAgent(BaseAgent):
    """
    Orchestrates the full hybrid retrieval pipeline:
      query → embedding → FAISS + BM25 → RRF → rerank → filter
    """

    name = "retriever_agent"

    async def _execute(self, input_data: RetrieverInput) -> RetrieverOutput:
        query = input_data.query.strip()
        if not query:
            return RetrieverOutput(
                request_id=input_data.request_id,
                chunks=[],
                success=True,
            )

        # ── 1. Embed the query ────────────────────────────────────────────────
        embedder = get_embedder()
        query_embedding = embedder.embed_single(query)

        # ── 2. Retrieve (hybrid search + rerank) ──────────────────────────────
        vector_store = get_vector_store()
        bm25_index = get_bm25_index()
        retriever = get_retriever()

        results: list[RetrievedResult] = retriever.retrieve(
            query=query,
            query_embedding=query_embedding,
            vector_store=vector_store,
            bm25_index=bm25_index,
        )

        # ── 3. Serialize to dicts ─────────────────────────────────────────────
        chunks = [
            {
                "chunk_id": r.chunk_id,
                "document_id": r.document_id,
                "text": r.text,
                "semantic_score": r.semantic_score,
                "bm25_score": r.bm25_score,
                "rrf_score": r.rrf_score,
                "rerank_score": r.rerank_score,
                "final_score": r.final_score,
                "metadata": r.metadata,
            }
            for r in results
        ]

        logger.info(
            "[RetrieverAgent] Retrieved %d chunks for query: '%.60s...'",
            len(chunks),
            query,
        )

        return RetrieverOutput(
            request_id=input_data.request_id,
            chunks=chunks,
            query_embedding_dim=query_embedding.shape[0],
            total_candidates=len(chunks),
            success=True,
        )
