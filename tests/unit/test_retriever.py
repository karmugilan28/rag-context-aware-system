"""
Unit tests for the Hybrid Retriever module.
Tests RRF fusion, score normalisation, and threshold filtering.
"""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from rag_pipeline.retriever import HybridRetriever, RetrievedResult


@pytest.fixture
def retriever():
    return HybridRetriever(
        top_k_retrieval=5,
        top_k_rerank=3,
        hybrid_alpha=0.7,
        relevance_threshold=0.0,  # No threshold for base tests
    )


@pytest.fixture
def mock_vector_store():
    """Mock FAISS vector store with predictable results."""
    store = MagicMock()
    store.search.return_value = [
        {
            "chunk_id": f"chunk_{i}",
            "text": f"Semantic result {i}: content about topic {i}",
            "document_id": f"doc_{i}",
            "metadata": {},
            "score": 1.0 - i * 0.1,
        }
        for i in range(5)
    ]
    return store


@pytest.fixture
def mock_bm25_index():
    """Mock BM25 index with overlapping results."""
    index = MagicMock()
    index.search.return_value = [
        {
            "chunk_id": f"chunk_{i}",
            "text": f"BM25 result {i}: keyword match {i}",
            "document_id": f"doc_{i}",
            "metadata": {},
            "score": 5.0 - i * 0.5,
        }
        for i in range(5)
    ]
    return index


class TestHybridRetriever:

    def test_retrieve_returns_results(self, retriever, mock_vector_store, mock_bm25_index):
        """Retriever should return results when indexes have data."""
        query_embedding = np.random.randn(384).astype(np.float32)
        results = retriever.retrieve(
            query="test query",
            query_embedding=query_embedding,
            vector_store=mock_vector_store,
            bm25_index=mock_bm25_index,
        )
        assert len(results) > 0

    def test_results_are_typed_correctly(self, retriever, mock_vector_store, mock_bm25_index):
        """Results should be RetrievedResult instances."""
        query_embedding = np.random.randn(384).astype(np.float32)
        results = retriever.retrieve(
            query="test query",
            query_embedding=query_embedding,
            vector_store=mock_vector_store,
            bm25_index=mock_bm25_index,
        )
        for r in results:
            assert isinstance(r, RetrievedResult)
            assert r.chunk_id
            assert r.text

    def test_results_respect_top_k(self, retriever, mock_vector_store, mock_bm25_index):
        """Number of results should not exceed top_k_rerank."""
        query_embedding = np.random.randn(384).astype(np.float32)
        results = retriever.retrieve(
            query="test",
            query_embedding=query_embedding,
            vector_store=mock_vector_store,
            bm25_index=mock_bm25_index,
        )
        assert len(results) <= retriever.top_k_rerank

    def test_results_ordered_by_score(self, retriever, mock_vector_store, mock_bm25_index):
        """Results should be ordered by descending final_score."""
        query_embedding = np.random.randn(384).astype(np.float32)
        results = retriever.retrieve(
            query="test",
            query_embedding=query_embedding,
            vector_store=mock_vector_store,
            bm25_index=mock_bm25_index,
        )
        if len(results) > 1:
            scores = [r.final_score for r in results]
            assert scores == sorted(scores, reverse=True), (
                "Results not ordered by descending score!"
            )

    def test_empty_vector_store(self, retriever, mock_bm25_index):
        """Should return empty results when vector store has nothing."""
        empty_store = MagicMock()
        empty_store.search.return_value = []
        empty_bm25 = MagicMock()
        empty_bm25.search.return_value = []

        query_embedding = np.random.randn(384).astype(np.float32)
        results = retriever.retrieve(
            query="test",
            query_embedding=query_embedding,
            vector_store=empty_store,
            bm25_index=empty_bm25,
        )
        assert results == []

    def test_relevance_threshold_filters(self):
        """Results below the relevance threshold should be filtered out."""
        retriever = HybridRetriever(
            top_k_retrieval=5,
            top_k_rerank=3,
            hybrid_alpha=0.7,
            relevance_threshold=0.99,  # Extremely high — should filter everything
        )
        mock_vs = MagicMock()
        mock_vs.search.return_value = [
            {"chunk_id": "c1", "text": "low score text", "document_id": "d1",
             "metadata": {}, "score": 0.1}
        ]
        mock_bm25 = MagicMock()
        mock_bm25.search.return_value = []

        query_embedding = np.random.randn(384).astype(np.float32)
        results = retriever.retrieve("test", query_embedding, mock_vs, mock_bm25)
        # All filtered out by threshold
        assert len(results) == 0

    def test_rrf_fusion_deduplicates(self, retriever):
        """RRF fusion should not return duplicate chunk_ids."""
        # Both indexes return the same chunks
        shared_chunks = [
            {"chunk_id": f"chunk_{i}", "text": f"shared content {i}",
             "document_id": "d1", "metadata": {}, "score": 1.0 - i * 0.1}
            for i in range(5)
        ]
        mock_vs = MagicMock()
        mock_vs.search.return_value = shared_chunks
        mock_bm25 = MagicMock()
        mock_bm25.search.return_value = shared_chunks

        query_embedding = np.random.randn(384).astype(np.float32)
        results = retriever.retrieve("test", query_embedding, mock_vs, mock_bm25)

        ids = [r.chunk_id for r in results]
        assert len(ids) == len(set(ids)), "Duplicate chunk_ids in results!"

    def test_hybrid_alpha_weighting(self):
        """Semantic-only retriever (alpha=1.0) should ignore BM25 results."""
        retriever = HybridRetriever(
            hybrid_alpha=1.0,
            top_k_retrieval=3,
            top_k_rerank=3,
            relevance_threshold=0.0,
        )
        semantic_chunks = [
            {"chunk_id": "sem_0", "text": "semantic only", "document_id": "d1",
             "metadata": {}, "score": 0.9}
        ]
        # BM25 returns completely different chunks
        bm25_chunks = [
            {"chunk_id": "bm25_0", "text": "keyword only", "document_id": "d2",
             "metadata": {}, "score": 10.0}
        ]
        mock_vs = MagicMock()
        mock_vs.search.return_value = semantic_chunks
        mock_bm25 = MagicMock()
        mock_bm25.search.return_value = bm25_chunks

        query_embedding = np.random.randn(384).astype(np.float32)
        results = retriever.retrieve("test", query_embedding, mock_vs, mock_bm25)

        # The semantic chunk should rank higher due to alpha=1.0
        if results:
            assert results[0].chunk_id == "sem_0"
