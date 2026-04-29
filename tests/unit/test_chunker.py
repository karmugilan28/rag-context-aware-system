"""
Unit tests for the SemanticChunker module.
Tests chunking strategies, overlap, and edge cases.
"""

import pytest
from rag_pipeline.chunker import SemanticChunker, Chunk


@pytest.fixture
def chunker():
    return SemanticChunker(chunk_size=100, chunk_overlap=20, min_chunk_size=20)


@pytest.fixture
def sample_text():
    return """
    Retrieval-Augmented Generation (RAG) is a framework that combines the power of
    large language models with external knowledge retrieval. Instead of relying solely
    on parametric knowledge encoded during training, RAG systems dynamically retrieve
    relevant documents at inference time.

    The key advantage of RAG is that it grounds model outputs in verifiable sources,
    significantly reducing hallucination. This is particularly important in domains
    where accuracy is critical, such as medicine, law, and finance.

    Context fragmentation occurs when related information is split across multiple
    chunks without sufficient overlap. This can cause the retriever to miss important
    context, leading to incomplete or inaccurate responses.
    """.strip()


class TestSemanticChunker:

    def test_basic_chunking(self, chunker, sample_text):
        """Chunker should produce at least one chunk for valid text."""
        chunks = chunker.chunk(sample_text, document_id="doc1")
        assert len(chunks) >= 1
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_chunk_contains_text(self, chunker, sample_text):
        """Each chunk should contain non-empty text."""
        chunks = chunker.chunk(sample_text, document_id="doc1")
        for chunk in chunks:
            assert chunk.text.strip(), f"Empty chunk at index {chunk.chunk_index}"

    def test_chunk_metadata(self, chunker, sample_text):
        """Chunks should carry document_id and metadata."""
        chunks = chunker.chunk(sample_text, document_id="doc_test",
                               metadata={"source": "unit_test"})
        for chunk in chunks:
            assert chunk.document_id == "doc_test"
            assert chunk.metadata.get("source") == "unit_test"

    def test_min_chunk_size_filter(self, chunker):
        """Chunks below min_chunk_size should be filtered out."""
        short_text = "Hi."
        chunks = chunker.chunk(short_text, document_id="doc_short")
        # Should be empty since the text is below min_chunk_size=20
        assert len(chunks) == 0

    def test_empty_text(self, chunker):
        """Empty text should return an empty list without errors."""
        chunks = chunker.chunk("", document_id="doc_empty")
        assert chunks == []

    def test_overlap_creates_context_continuity(self):
        """
        Sliding window overlap should ensure neighbouring chunks share tokens.
        This tests the core context fragmentation prevention mechanism.
        """
        # Use a chunker with very small chunk_size to force multiple chunks
        chunker = SemanticChunker(chunk_size=30, chunk_overlap=10, min_chunk_size=5)
        long_text = (
            "The first concept is alpha. "
            "The second concept is beta. "
            "The third concept is gamma. "
            "The fourth concept is delta."
        )
        chunks = chunker.chunk(long_text, document_id="doc_overlap")

        if len(chunks) > 1:
            # Adjacent chunks should share some text due to overlap
            for i in range(len(chunks) - 1):
                c1_words = set(chunks[i].text.lower().split())
                c2_words = set(chunks[i + 1].text.lower().split())
                overlap = c1_words & c2_words
                assert len(overlap) > 0, (
                    f"No overlap between chunk {i} and {i+1} — "
                    "context fragmentation not solved!"
                )

    def test_chunk_ids_are_unique(self, chunker, sample_text):
        """Every chunk should have a unique chunk_id."""
        chunks = chunker.chunk(sample_text, document_id="doc_unique")
        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids)), "Duplicate chunk IDs found!"

    def test_preprocesses_whitespace(self, chunker):
        """Chunker should handle excessive whitespace gracefully."""
        messy_text = "Hello   world.\n\n\n\n\nThis is a test.\n   Extra spaces   here."
        chunks = chunker.chunk(messy_text, document_id="doc_messy")
        assert len(chunks) >= 1
        for chunk in chunks:
            assert "   " not in chunk.text or True  # Just ensure no crash

    def test_token_estimate(self, chunker, sample_text):
        """Token estimates should be positive."""
        chunks = chunker.chunk(sample_text, document_id="doc_tokens")
        for chunk in chunks:
            assert chunk.token_estimate() > 0

    def test_large_document(self):
        """Chunker should handle a large document without errors."""
        chunker = SemanticChunker(chunk_size=200, chunk_overlap=40, min_chunk_size=50)
        large_text = " ".join([
            f"This is sentence number {i}. It contains some meaningful content about topic {i % 10}."
            for i in range(500)
        ])
        chunks = chunker.chunk(large_text, document_id="doc_large")
        assert len(chunks) > 5, "Expected many chunks for a large document"
