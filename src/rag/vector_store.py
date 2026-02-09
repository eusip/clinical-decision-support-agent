"""ChromaDB vector store for document storage and retrieval."""

from pathlib import Path
from typing import List, NamedTuple, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings


class RetrievedChunk(NamedTuple):
    """Chunk retrieved from vector store with similarity score."""

    text: str
    page_number: int
    chunk_id: str
    score: float
    metadata: dict = {}  # Section, subsection, section_type, etc.


class VectorStore:
    """ChromaDB wrapper for document storage and retrieval."""

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        """Initialize ChromaDB client.

        Args:
            persist_dir: Directory for persistent storage
            collection_name: Name of the collection
        """
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name

        # Initialize persistent client
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(
        self,
        chunk_ids: List[str],
        texts: List[str],
        embeddings: List[List[float]],
        metadatas: List[dict],
    ) -> None:
        """Store documents with embeddings and metadata.

        Args:
            chunk_ids: Unique identifiers for each chunk
            texts: Text content of each chunk
            embeddings: Embedding vectors
            metadatas: Metadata dicts (page_number, has_table, etc.)
        """
        self.collection.add(
            ids=chunk_ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 7,
    ) -> List[RetrievedChunk]:
        """Semantic search for relevant chunks.

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return

        Returns:
            List of RetrievedChunk objects ordered by relevance
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        chunks: List[RetrievedChunk] = []

        # Handle empty results
        if not results["ids"] or not results["ids"][0]:
            return chunks

        for i in range(len(results["ids"][0])):
            # Convert cosine distance to similarity score (1 - distance)
            score = 1.0 - float(results["distances"][0][i])
            metadata = results["metadatas"][0][i]

            chunks.append(
                RetrievedChunk(
                    text=results["documents"][0][i],
                    page_number=metadata.get("page_number", 0),
                    chunk_id=results["ids"][0][i],
                    score=score,
                    metadata=metadata,
                )
            )

        return chunks

    def collection_exists(self) -> bool:
        """Check if collection has documents.

        Returns:
            True if collection has documents
        """
        return self.collection.count() > 0

    def count(self) -> int:
        """Return number of documents in collection.

        Returns:
            Document count
        """
        return self.collection.count()

    def reset(self) -> None:
        """Delete all documents from collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
