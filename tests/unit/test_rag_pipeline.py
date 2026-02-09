"""Unit tests for RAGPipeline."""

from unittest.mock import MagicMock

import pytest

from src.rag.pipeline import RAGPipeline, RAGResult
from src.rag.vector_store import RetrievedChunk as VSRetrievedChunk
from src.data.models import Citation


class TestRAGPipeline:
    """Tests for RAGPipeline."""

    def test_pipeline_initialization(self, mock_gemini_client, temp_vector_store):
        """Test initializing RAGPipeline."""
        pipeline = RAGPipeline(
            vector_store=temp_vector_store,
            llm_client=mock_gemini_client,
        )

        assert pipeline.vector_store == temp_vector_store
        assert pipeline.llm == mock_gemini_client

    def test_retrieve_documents(self, mock_gemini_client, temp_vector_store):
        """Test document retrieval."""
        # Add test documents
        temp_vector_store.add_documents(
            chunk_ids=["chunk_001"],
            texts=["Lung cancer referral guidelines"],
            embeddings=[[0.1] * 3072],
            metadatas=[{"page_number": 10, "section": "Clinical"}],
        )

        pipeline = RAGPipeline(temp_vector_store, mock_gemini_client)
        results = pipeline.retrieve("lung cancer", top_k=1)

        assert len(results) == 1
        assert isinstance(results[0], VSRetrievedChunk)

    def test_query_full_pipeline(self, mock_gemini_client, temp_vector_store):
        """Test full RAG query."""
        # Add test documents
        temp_vector_store.add_documents(
            chunk_ids=["chunk_001"],
            texts=["Refer people with unexplained haemoptysis"],
            embeddings=[[0.1] * 3072],
            metadatas=[{"page_number": 10, "section": "Clinical"}],
        )

        pipeline = RAGPipeline(temp_vector_store, mock_gemini_client)
        result = pipeline.query(
            query="What are lung cancer symptoms?",
            system_prompt="You are a medical assistant",
            top_k=1,
        )

        assert isinstance(result, RAGResult)
        assert result.answer is not None
        assert len(result.citations) >= 0
        assert len(result.chunks_used) == 1


class TestRAGResult:
    """Tests for RAGResult."""

    def test_rag_result_creation(self):
        """Test creating RAGResult."""
        result = RAGResult(
            answer="Test answer",
            citations=[Citation(source="NG12", page=10, chunk_id="test", excerpt="test")],
            chunks_used=[],
        )

        assert result.answer == "Test answer"
        assert len(result.citations) == 1
