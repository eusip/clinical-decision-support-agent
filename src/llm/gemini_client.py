"""Gemini client for OpenRouter API (OpenAI-compatible format)."""

import os
from typing import Any, Dict, List, Optional

import requests

from src.llm.embedding_cache import EmbeddingCache


class GeminiClient:
    """OpenRouter client for Gemini models (OpenAI-compatible API)."""

    BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(self, api_key: Optional[str] = None, use_cache: bool = True) -> None:
        """Initialize client with API key.

        Args:
            api_key: OpenRouter API key. If not provided, uses OPENROUTER_API_KEY env var.
            use_cache: Whether to use embedding cache (default: True)
        """
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError("OpenRouter API key required")

        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Clinical Decision Support Agent",
        }

        self.use_cache = use_cache
        self._cache: Optional[EmbeddingCache] = None

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using google/gemini-embedding-001 with caching.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors (each 3072 dimensions)

        Raises:
            requests.HTTPError: If API request fails
        """
        url = f"{self.BASE_URL}/embeddings"
        embeddings: List[List[float]] = [None] * len(texts)

        # Initialize cache if needed
        if self.use_cache and self._cache is None:
            self._cache = EmbeddingCache()
            print(f"📦 Embedding cache: {self._cache.get_stats()['total_cached']} cached")

        # Check cache for existing embeddings
        if self.use_cache and self._cache:
            cached_results, missing_indices = self._cache.get_batch(texts)

            # Fill in cached embeddings
            for i, embedding in enumerate(cached_results):
                if embedding is not None:
                    embeddings[i] = embedding

            # If all cached, return immediately
            if not missing_indices:
                return embeddings

            # Only call API for missing texts
            texts_to_embed = [texts[i] for i in missing_indices]
        else:
            texts_to_embed = texts
            missing_indices = list(range(len(texts)))

        # Call API for missing embeddings
        print(f"🔢 Generating {len(texts_to_embed)} embeddings via API...")
        new_embeddings: List[List[float]] = []

        for text in texts_to_embed:
            response = requests.post(
                url,
                headers=self.headers,
                json={
                    "model": "google/gemini-embedding-001",
                    "input": text,
                },
                timeout=30,
            )
            response.raise_for_status()
            data: Dict[str, Any] = response.json()
            new_embeddings.append(data["data"][0]["embedding"])

        # Fill in new embeddings and update cache
        for idx, embedding in zip(missing_indices, new_embeddings):
            embeddings[idx] = embedding

        # Save to cache
        if self.use_cache and self._cache:
            self._cache.set_batch(texts_to_embed, new_embeddings)
            self._cache.save()
            print(f"📊 Cache stats: {self._cache.get_stats()['hit_rate']} hit rate")

        return embeddings

    def generate(
        self, prompt: str, temperature: float = 0.1, max_tokens: Optional[int] = None
    ) -> str:
        """Generate text using google/gemini-2.5-flash.

        Args:
            prompt: The prompt text
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text response

        Raises:
            requests.HTTPError: If API request fails
        """
        url = f"{self.BASE_URL}/chat/completions"

        payload: Dict[str, Any] = {
            "model": "google/gemini-2.5-flash",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens

        response = requests.post(url, headers=self.headers, json=payload, timeout=60)
        response.raise_for_status()
        data: Dict[str, Any] = response.json()
        return data["choices"][0]["message"]["content"]

    def generate_chat(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str,
        temperature: float = 0.1,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate chat response with conversation history.

        Args:
            messages: List of message dicts with 'role' and 'content' keys
            system_prompt: System prompt to prepend
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate

        Returns:
            Generated response text

        Raises:
            requests.HTTPError: If API request fails
        """
        url = f"{self.BASE_URL}/chat/completions"

        # Prepend system prompt
        full_messages = [{"role": "system", "content": system_prompt}] + messages

        payload: Dict[str, Any] = {
            "model": "google/gemini-2.5-flash",
            "messages": full_messages,
            "temperature": temperature,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens

        response = requests.post(url, headers=self.headers, json=payload, timeout=60)
        response.raise_for_status()
        data: Dict[str, Any] = response.json()
        return data["choices"][0]["message"]["content"]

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
