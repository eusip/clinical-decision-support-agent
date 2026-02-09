"""Unit tests for VectorStore."""

import pytest

from src.rag.vector_store import VectorStore, RetrievedChunk


class TestVectorStore:
    """Tests for VectorStore."""

    def test_vector_store_creation(self, temp_vector_store):
        """Test creating a vector store."""
        assert temp_vector_store.collection_name == "test_collection"
        assert temp_vector_store.persist_dir.exists()

    def test_add_documents(self, temp_vector_store):
        """Test adding documents to the store."""
        chunk_ids = ["chunk_001", "chunk_002"]
        texts = ["Text content 1", "Text content 2"]
        embeddings = [[0.1] * 3072, [0.2] * 3072]
        metadatas = [
            {"page_number": 10, "section": "Clinical"},
            {"page_number": 20, "section": "Reference"},
        ]

        temp_vector_store.add_documents(chunk_ids, texts, embeddings, metadatas)

        assert temp_vector_store.count() == 2

    def test_collection_exists_empty(self, temp_vector_store):
        """Test collection_exists returns False for empty collection."""
        assert temp_vector_store.collection_exists() is False

    def test_collection_exists_with_data(self, temp_vector_store):
        """Test collection_exists returns True with data."""
        temp_vector_store.add_documents(
            chunk_ids=["chunk_001"],
            texts=["Test text"],
            embeddings=[[0.1] * 3072],
            metadatas=[{"page_number": 10}],
        )

        assert temp_vector_store.collection_exists() is True

    def test_search_documents(self, temp_vector_store):
        """Test searching documents."""
        # Add some documents
        temp_vector_store.add_documents(
            chunk_ids=["chunk_001", "chunk_002", "chunk_003"],
            texts=["Lung cancer referral", "Breast cancer screening", "Diabetes management"],
            embeddings=[[0.1] * 3072, [0.2] * 3072, [0.3] * 3072],
            metadatas=[
                {"page_number": 10, "section": "Clinical"},
                {"page_number": 20, "section": "Clinical"},
                {"page_number": 30, "section": "Reference"},
            ],
        )

        # Search with a query embedding
        query_embedding = [0.15] * 3072  # Close to first document
        results = temp_vector_store.search(query_embedding, top_k=2)

        assert len(results) <= 2
        assert all(isinstance(r, RetrievedChunk) for r in results)
        assert all(r.score >= 0.0 and r.score <= 1.0 for r in results)

    def test_search_returns_metadata(self, temp_vector_store):
        """Test that search returns chunk metadata."""
        temp_vector_store.add_documents(
            chunk_ids=["chunk_001"],
            texts=["Test text"],
            embeddings=[[0.1] * 3072],
            metadatas=[{"page_number": 10, "section": "Clinical", "has_table": True}],
        )

        results = temp_vector_store.search([0.1] * 3072, top_k=1)

        assert len(results) == 1
        assert results[0].metadata.get("page_number") == 10
        assert results[0].metadata.get("section") == "Clinical"

    def test_search_empty_collection(self, temp_vector_store):
        """Test searching empty collection returns empty list."""
        results = temp_vector_store.search([0.1] * 3072, top_k=5)

        assert results == []

    def test_count_empty(self, temp_vector_store):
        """Test count on empty collection."""
        assert temp_vector_store.count() == 0

    def test_count_with_documents(self, temp_vector_store):
        """Test count with documents."""
        temp_vector_store.add_documents(
            chunk_ids=["chunk_001", "chunk_002"],
            texts=["Text 1", "Text 2"],
            embeddings=[[0.1] * 3072, [0.2] * 3072],
            metadatas=[{"page_number": 10}, {"page_number": 20}],
        )

        assert temp_vector_store.count() == 2

    def test_reset_collection(self, temp_vector_store):
        """Test resetting the collection."""
        # Add documents
        temp_vector_store.add_documents(
            chunk_ids=["chunk_001"],
            texts=["Test"],
            embeddings=[[0.1] * 3072],
            metadatas=[{"page_number": 10}],
        )

        assert temp_vector_store.count() == 1

        # Reset
        temp_vector_store.reset()

        assert temp_vector_store.count() == 0


class TestRetrievedChunk:
    """Tests for RetrievedChunk named tuple."""

    def test_retrieved_chunk_creation(self):
        """Test creating a RetrievedChunk."""
        chunk = RetrievedChunk(
            text="Test content",
            page_number=10,
            chunk_id="ng12_0010_0001",
            score=0.95,
            metadata={"section": "Clinical"},
        )

        assert chunk.text == "Test content"
        assert chunk.page_number == 10
        assert chunk.chunk_id == "ng12_0010_0001"
        assert chunk.score == 0.95
        assert chunk.metadata["section"] == "Clinical"

    def test_retrieved_chunk_with_empty_metadata(self):
        """Test RetrievedChunk with empty metadata."""
        chunk = RetrievedChunk(
            text="Test",
            page_number=1,
            chunk_id="test",
            score=0.5,
            metadata={},
        )

        assert chunk.metadata == {}
