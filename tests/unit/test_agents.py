"""
Unit tests for the Agent layer.
Tests individual agents with mocked dependencies.
"""

import pytest
import numpy as np
from unittest.mock import AsyncMock, MagicMock, patch

from agents.retriever_agent import RetrieverAgent, RetrieverInput
from agents.validator_agent import ValidatorAgent, ValidatorInput
from agents.context_manager_agent import ContextManagerAgent, ContextManagerInput


class TestValidatorAgent:
    """ValidatorAgent can be unit tested without LLM calls."""

    @pytest.fixture
    def agent(self):
        return ValidatorAgent()

    @pytest.mark.asyncio
    async def test_empty_answer_fails(self, agent):
        input_ = ValidatorInput(request_id="r1", answer="", query="Test?")
        output = await agent.run(input_)
        assert output.passed is False
        assert "empty_response" in output.flags

    @pytest.mark.asyncio
    async def test_grounded_answer_passes(self, agent):
        chunks = [
            {
                "text": "Machine learning is a subset of artificial intelligence "
                        "that enables systems to learn from data automatically.",
                "document_id": "d1",
                "final_score": 0.9,
            }
        ]
        answer = (
            "Machine learning enables systems to learn from data automatically "
            "and is a core subset of artificial intelligence."
        )
        input_ = ValidatorInput(
            request_id="r1",
            answer=answer,
            query="What is machine learning?",
            retrieved_chunks=chunks,
        )
        output = await agent.run(input_)
        assert output.success is True
        assert output.grounding_score > 0.0

    @pytest.mark.asyncio
    async def test_filters_email_from_answer(self, agent):
        chunks = [{"text": "Contact admin@example.com for help.", "document_id": "d1", "final_score": 0.8}]
        input_ = ValidatorInput(
            request_id="r1",
            answer="Please contact admin@example.com for further assistance.",
            query="How do I get help?",
            retrieved_chunks=chunks,
        )
        output = await agent.run(input_)
        assert "admin@example.com" not in output.filtered_answer

    @pytest.mark.asyncio
    async def test_hallucination_risk_classification(self, agent):
        # Very low grounding → high hallucination risk
        input_ = ValidatorInput(
            request_id="r1",
            answer="The moon is made of green cheese and orbits Mars every day.",
            query="Tell me about the moon.",
            retrieved_chunks=[{"text": "The sun is a star.", "document_id": "d1", "final_score": 0.3}],
        )
        output = await agent.run(input_)
        assert output.hallucination_risk in ("low", "medium", "high")  # Must be classified

    @pytest.mark.asyncio
    async def test_confidence_score_range(self, agent):
        input_ = ValidatorInput(
            request_id="r1",
            answer="This is a reasonable answer to the question.",
            query="Test query",
            retrieved_chunks=[{"text": "reasonable answer question", "document_id": "d1", "final_score": 0.7}],
        )
        output = await agent.run(input_)
        assert 0.0 <= output.confidence_score <= 1.0
        assert 0.0 <= output.grounding_score <= 1.0


class TestRetrieverAgent:
    """RetrieverAgent integration-style unit test with mocked indexes."""

    @pytest.mark.asyncio
    async def test_empty_query_returns_empty(self):
        agent = RetrieverAgent()
        input_ = RetrieverInput(request_id="r1", query="")

        # Patch internals to avoid loading real models
        with patch("agents.retriever_agent.get_embedder") as mock_emb, \
             patch("agents.retriever_agent.get_vector_store") as mock_vs, \
             patch("agents.retriever_agent.get_bm25_index") as mock_bm25, \
             patch("agents.retriever_agent.get_retriever") as mock_ret:

            output = await agent.run(input_)
            assert output.chunks == []

    @pytest.mark.asyncio
    async def test_retriever_returns_chunks(self):
        from rag_pipeline.retriever import RetrievedResult

        agent = RetrieverAgent()
        input_ = RetrieverInput(request_id="r1", query="What is RAG?")

        mock_result = RetrievedResult(
            chunk_id="c1",
            document_id="d1",
            text="RAG is retrieval augmented generation.",
            semantic_score=0.9,
            bm25_score=2.0,
            rrf_score=0.05,
            rerank_score=None,
            final_score=0.85,
            metadata={},
        )

        with patch("agents.retriever_agent.get_embedder") as mock_emb, \
             patch("agents.retriever_agent.get_vector_store") as mock_vs, \
             patch("agents.retriever_agent.get_bm25_index") as mock_bm25, \
             patch("agents.retriever_agent.get_retriever") as mock_ret:

            mock_emb.return_value.embed_single.return_value = np.zeros(384, dtype=np.float32)
            mock_ret.return_value.retrieve.return_value = [mock_result]

            output = await agent.run(input_)

        assert output.success is True
        assert len(output.chunks) == 1
        assert output.chunks[0]["chunk_id"] == "c1"
