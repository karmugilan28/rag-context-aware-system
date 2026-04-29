"""
Unit tests for the Context Manager (MCP, Token Budget, Memory).
"""

import pytest
from context_manager.mcp import MCPContext, ContextLayer
from context_manager.token_budget import TokenBudgetManager


class TestMCPContext:

    def test_context_snapshot(self):
        """Snapshot should return all required keys."""
        mcp = MCPContext(
            session_id="test_session",
            query="What is RAG?",
        )
        mcp.system_context = ContextLayer(
            name="system", content="You are a helpful assistant.", priority=100
        )
        mcp.retrieved_context = ContextLayer(
            name="retrieved", content="RAG stands for Retrieval-Augmented Generation.", priority=80
        )
        mcp.compute_total_tokens()
        snap = mcp.snapshot()

        assert "system_tokens" in snap
        assert "user_tokens" in snap
        assert "retrieved_tokens" in snap
        assert "total_tokens" in snap
        assert "budget_used_pct" in snap
        assert "compressed" in snap

    def test_token_budget_usage(self):
        """Budget usage fraction should be correctly computed."""
        mcp = MCPContext(budget_limit=1000)
        mcp.system_context = ContextLayer(name="s", content="a" * 400)
        mcp.user_context = ContextLayer(name="u", content="b" * 400)
        mcp.retrieved_context = ContextLayer(name="r", content="")
        mcp.compute_total_tokens()

        usage = mcp.budget_used_pct()
        assert 0.0 <= usage <= 1.0

    def test_prompt_string_contains_all_layers(self):
        """to_prompt_string should include all non-empty layers."""
        mcp = MCPContext(query="Test query")
        mcp.system_context = ContextLayer(name="s", content="System instructions here.")
        mcp.user_context = ContextLayer(name="u", content="User said hello before.")
        mcp.retrieved_context = ContextLayer(name="r", content="Relevant document text.")

        prompt = mcp.to_prompt_string()
        assert "System instructions here." in prompt
        assert "User said hello before." in prompt
        assert "Relevant document text." in prompt
        assert "Test query" in prompt

    def test_empty_layers_excluded(self):
        """Empty context layers should not produce empty sections."""
        mcp = MCPContext(query="Simple query")
        mcp.system_context = ContextLayer(name="s", content="System text.")
        mcp.user_context = ContextLayer(name="u", content="")  # Empty
        mcp.retrieved_context = ContextLayer(name="r", content="")  # Empty

        prompt = mcp.to_prompt_string()
        assert "System text." in prompt
        assert "Conversation History" not in prompt  # Empty layer omitted
        assert "Retrieved Context" not in prompt     # Empty layer omitted

    def test_context_layer_token_estimate(self):
        """Token count should be estimated for non-empty content."""
        layer = ContextLayer(name="test", content="a" * 400)
        assert layer.token_count > 0


class TestTokenBudgetManager:

    @pytest.fixture
    def budget(self):
        return TokenBudgetManager(
            max_tokens=1000,
            system_tokens=100,
            user_tokens=200,
            retrieved_tokens=600,
        )

    def test_fit_to_budget_no_truncation(self, budget):
        """Short text should not be truncated."""
        text = "Short text."
        result, truncated = budget.fit_to_budget(text, 500)
        assert result == text
        assert truncated is False

    def test_fit_to_budget_truncates(self, budget):
        """Text exceeding budget should be truncated with a marker."""
        long_text = "word " * 2000  # ~500 tokens
        result, truncated = budget.fit_to_budget(long_text, 50)
        assert truncated is True
        assert "truncated" in result.lower()
        assert len(result) < len(long_text)

    def test_allocate_retrieved_context(self, budget):
        """Context allocation should respect token budget."""
        chunks = [
            {"text": "A" * 100, "document_id": "d1", "final_score": 0.9},
            {"text": "B" * 100, "document_id": "d2", "final_score": 0.8},
            {"text": "C" * 100, "document_id": "d3", "final_score": 0.7},
        ]
        result = budget.allocate_retrieved_context(chunks, budget=200)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_allocate_empty_chunks(self, budget):
        """Empty chunk list should return empty string."""
        result = budget.allocate_retrieved_context([], budget=1000)
        assert result == ""

    def test_count_tokens_nonempty(self, budget):
        """Token count should be positive for non-empty text."""
        count = budget.count("Hello world, this is a test sentence.")
        assert count > 0
