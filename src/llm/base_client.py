"""Abstract base class for LLM clients."""

from abc import ABC, abstractmethod
from typing import List, Optional


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        pass

    @abstractmethod
    def generate(
        self, prompt: str, temperature: float = 0.1, max_tokens: Optional[int] = None
    ) -> str:
        """Generate text from prompt.

        Args:
            prompt: The prompt text
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text response
        """
        pass

    @abstractmethod
    def generate_chat(
        self,
        messages: List[dict],
        system_prompt: str,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate chat response with conversation history.

        Args:
            messages: List of message dicts with 'role' and 'content' keys
            system_prompt: System prompt
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated response text
        """
        pass

    def generate_with_grounding(
        self,
        query: str,
        context: str,
        system_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        """Generate RAG response with grounded context.

        Args:
            query: User query
            context: Retrieved context from vector store
            system_prompt: System prompt
            temperature: Sampling temperature

        Returns:
            Generated response text
        """
        prompt = f"""{system_prompt}

Context from NG12 Guidelines:
{context}

User Query: {query}

Please provide a response based on the context above. Include citations to specific guideline sections when applicable."""

        return self.generate(prompt, temperature=temperature)
