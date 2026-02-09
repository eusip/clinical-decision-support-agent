"""End-to-end RAG tests with real LLM calls (optional).

These tests require a valid OpenRouter API key and make real API calls.
They are marked with 'e2e' and skipped by default.

To run these tests:
    pytest tests/integration/test_rag_end_to_end.py -v --e2e
"""

import os

import pytest

from src.config import get_settings
from src.llm.gemini_client import GeminiClient
from src.rag.pipeline import RAGPipeline
from src.rag.vector_store import VectorStore


# Skip all tests in this module by default
pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(
        not os.getenv("RUN_E2E_TESTS"),
        reason="Set RUN_E2E_TESTS=1 to run end-to-end tests",
    ),
]


class TestRAGPipelineE2E:
    """End-to-end tests for RAG pipeline with real LLM calls."""

    @pytest.fixture
    def real_pipeline(self):
        """Create RAG pipeline with real dependencies."""
        settings = get_settings()
        store = VectorStore(settings.chroma_path, settings.chroma_collection_name)
        client = GeminiClient(settings.openrouter_api_key)
        return RAGPipeline(store, client)

    def test_retrieve_with_real_embeddings(self, real_pipeline):
        """Test document retrieval with real embeddings."""
        results = real_pipeline.retrieve(
            query="lung cancer referral guidelines",
            top_k=3,
        )

        assert len(results) > 0
        assert all(r.score > 0 for r in results)
        assert all(len(r.text) > 0 for r in results)

    def test_query_with_real_llm(self, real_pipeline):
        """Test full RAG query with real LLM."""
        result = real_pipeline.query(
            query="What are the criteria for urgent lung cancer referral?",
            system_prompt="You are a clinical guidelines assistant.",
            top_k=3,
        )

        assert len(result.answer) > 0
        assert len(result.chunks_used) > 0
        # LLM should generate meaningful response
        assert "cancer" in result.answer.lower() or "referral" in result.answer.lower()

    def test_citations_extracted(self, real_pipeline):
        """Test that citations are extracted from LLM response."""
        result = real_pipeline.query(
            query="What are NG12 guidelines for haemoptysis?",
            system_prompt="Include specific page citations in your response.",
            top_k=3,
        )

        # Should have citations from retrieved chunks
        assert len(result.citations) > 0
        # Verify citation structure
        for citation in result.citations:
            assert citation.page > 0
            assert len(citation.excerpt) > 0
