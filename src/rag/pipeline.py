"""RAG pipeline for retrieval and generation."""

import json
import re
from typing import List, NamedTuple, Optional

from src.data.models import Citation, RetrievedChunk
from src.llm.gemini_client import GeminiClient
from src.rag.vector_store import RetrievedChunk as VSRetrievedChunk, VectorStore


class RAGResult(NamedTuple):
    """RAG pipeline output."""

    answer: str
    citations: List[Citation]
    chunks_used: List[RetrievedChunk]


class RAGPipeline:
    """Orchestrates retrieval and generation for RAG."""

    def __init__(self, vector_store: VectorStore, llm_client: GeminiClient) -> None:
        """Initialize pipeline with dependencies.

        Args:
            vector_store: ChromaDB vector store
            llm_client: Gemini/OpenRouter client
        """
        self.vector_store = vector_store
        self.llm = llm_client

    def retrieve(self, query: str, top_k: int = 7) -> List[VSRetrievedChunk]:
        """Retrieve relevant chunks from vector store.

        Args:
            query: Search query
            top_k: Number of results to return

        Returns:
            List of retrieved chunks
        """
        # Embed query
        query_embedding = self.llm.embed([query])[0]

        # Search vector store
        return self.vector_store.search(query_embedding, top_k=top_k)

    def query(
        self,
        query: str,
        system_prompt: str,
        top_k: int = 7,
        temperature: float = 0.1,
        conversation_messages: list[dict] | None = None,
    ) -> RAGResult:
        """Execute full RAG query.

        Args:
            query: User query
            system_prompt: System prompt for LLM
            top_k: Number of chunks to retrieve
            temperature: LLM temperature

        Returns:
            RAGResult with answer, citations, and chunks used
        """
        # 1. Retrieve relevant chunks
        retrieved = self.retrieve(query, top_k=top_k)

        # 2. Build context from chunks with section metadata
        context_parts = []
        for i, chunk in enumerate(retrieved, 1):
            section = chunk.metadata.get("section", "Unknown")
            subsection = chunk.metadata.get("subsection", "")
            section_info = f"{section} > {subsection}" if subsection else section
            context_parts.append(
                f"[Document {i}] {section_info}, p.{chunk.page_number}:\n{chunk.text}"
            )
        context = "\n\n".join(context_parts)

        # 3. Call LLM with context
        if conversation_messages:
            # Use chat format with conversation history
            messages = conversation_messages + [{"role": "user", "content": f"Context from NG12 Guidelines:\n{context}\n\nBased on the above context, please answer: {query}"}]
            response = self.llm.generate_chat(messages, system_prompt, temperature=temperature)
        else:
            full_prompt = f"""{system_prompt}

Context from NG12 Guidelines:
{context}

User Query: {query}

Please provide a response based on the context above. Include citations in the format [NG12 > Section, p.X] or [NG12 > Section > Subsection, p.X] where X is the page number.

Respond in JSON format:
{{
    "answer": "your detailed response",
    "citations": [
        {{"page": 5, "excerpt": "relevant text"}}
    ]
}}"""
            response = self.llm.generate(full_prompt, temperature=temperature)

        # 4. Parse response and extract citations
        answer, citations = self._parse_response(response, retrieved)

        # Convert VSRetrievedChunk to data.models.RetrievedChunk
        chunks_used = [
            RetrievedChunk(
                text=chunk.text,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                score=chunk.score,
                metadata=chunk.metadata,
            )
            for chunk in retrieved
        ]

        return RAGResult(
            answer=answer,
            citations=citations,
            chunks_used=chunks_used,
        )

    def _parse_response(
        self,
        response: str,
        retrieved_chunks: List[VSRetrievedChunk],
    ) -> tuple[str, List[Citation]]:
        """Parse LLM response to extract answer and citations.

        Args:
            response: Raw LLM response
            retrieved_chunks: Chunks used for context

        Returns:
            Tuple of (answer text, list of citations)
        """
        answer = response
        citations: List[Citation] = []

        # Try to parse as JSON
        try:
            # Look for JSON block
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                answer = data.get("answer", response)
                citation_data = data.get("citations", [])

                for cit in citation_data:
                    page = cit.get("page", 0)
                    excerpt = cit.get("excerpt", "")

                    # Find matching chunk with metadata
                    chunk_id = ""
                    section = ""
                    subsection = ""
                    for chunk in retrieved_chunks:
                        if chunk.page_number == page:
                            chunk_id = chunk.chunk_id
                            section = chunk.metadata.get("section", "")
                            subsection = chunk.metadata.get("subsection", "")
                            break

                    # Build rich source string
                    if section and subsection:
                        source = f"NG12 > {section} > {subsection}"
                    elif section:
                        source = f"NG12 > {section}"
                    else:
                        source = "NG12"

                    citations.append(
                        Citation(
                            source=source,
                            page=page,
                            chunk_id=chunk_id,
                            excerpt=excerpt,
                        )
                    )
        except json.JSONDecodeError:
            # If JSON parsing fails, use raw response
            pass

        # If no citations extracted, create from retrieved chunks with rich metadata
        if not citations and retrieved_chunks:
            for chunk in retrieved_chunks[:3]:  # Top 3 chunks
                section = chunk.metadata.get("section", "")
                subsection = chunk.metadata.get("subsection", "")

                if section and subsection:
                    source = f"NG12 > {section} > {subsection}"
                elif section:
                    source = f"NG12 > {section}"
                else:
                    source = "NG12"

                citations.append(
                    Citation(
                        source=source,
                        page=chunk.page_number,
                        chunk_id=chunk.chunk_id,
                        excerpt=chunk.text[:200] + "...",
                    )
                )

        return answer, citations
