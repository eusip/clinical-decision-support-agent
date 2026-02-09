"""Google Vertex AI client implementation using google-genai SDK."""

import os
from typing import List, Optional

from google import genai
from google.genai import types

from src.llm.base_client import BaseLLMClient
from src.llm.embedding_cache import EmbeddingCache


class VertexAIClient(BaseLLMClient):
    """Google Vertex AI client using google-genai SDK."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        project: Optional[str] = None,
        location: Optional[str] = None,
        use_cache: bool = True,
    ) -> None:
        """Initialize client with Vertex AI authentication.

        Supports two authentication methods:
        1. API Key: Set GOOGLE_API_KEY env var or pass api_key
        2. Application Default Credentials: Set GOOGLE_CLOUD_PROJECT

        Args:
            api_key: Google API key for authentication
            project: Google Cloud project ID (for ADC)
            location: Google Cloud location (default: us-central1)
            use_cache: Whether to use embedding cache (default: True)
        """
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        self.project = project or os.getenv("GOOGLE_CLOUD_PROJECT")
        self.location = location or os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")

        # Initialize client based on authentication method
        if self.api_key:
            # API Key authentication (simpler, for development)
            self.client = genai.Client(api_key=self.api_key)
        elif self.project:
            # Application Default Credentials (for production/GCP)
            self.client = genai.Client(
                vertexai=True,
                project=self.project,
                location=self.location,
            )
        else:
            raise ValueError(
                "Either GOOGLE_API_KEY or GOOGLE_CLOUD_PROJECT must be set"
            )

        self.embedding_model = os.getenv(
            "VERTEX_AI_EMBEDDING_MODEL", "gemini-embedding-001"
        )
        self.generation_model = os.getenv(
            "VERTEX_AI_MODEL", "gemini-2.5-flash"
        )
        self.use_cache = use_cache
        self._cache: Optional[EmbeddingCache] = None

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using Vertex AI.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors (default 3072 dimensions)
        """
        embeddings: List[Optional[List[float]]] = [None] * len(texts)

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
                return embeddings  # type: ignore

            # Only call API for missing texts
            texts_to_embed = [texts[i] for i in missing_indices]
        else:
            texts_to_embed = texts
            missing_indices = list(range(len(texts)))

        # Call Vertex AI API for missing embeddings
        print(f"🔢 Generating {len(texts_to_embed)} embeddings via Vertex AI...")

        response = self.client.models.embed_content(
            model=self.embedding_model,
            contents=texts_to_embed,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
            ),
        )

        # Extract embeddings from response
        new_embeddings = [emb.values for emb in response.embeddings]

        # Fill in new embeddings
        for idx, embedding in zip(missing_indices, new_embeddings):
            embeddings[idx] = embedding

        # Save to cache
        if self.use_cache and self._cache:
            self._cache.set_batch(texts_to_embed, new_embeddings)
            self._cache.save()
            print(f"📊 Cache stats: {self._cache.get_stats()['hit_rate']} hit rate")

        return embeddings  # type: ignore

    def generate(
        self, prompt: str, temperature: float = 0.1, max_tokens: Optional[int] = None
    ) -> str:
        """Generate text using Vertex AI.

        Args:
            prompt: The prompt text
            temperature: Sampling temperature (0.0 to 1.0)
            max_tokens: Maximum tokens to generate

        Returns:
            Generated text response
        """
        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
        )

        response = self.client.models.generate_content(
            model=self.generation_model,
            contents=prompt,
            config=config,
        )

        return response.text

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
        # Convert OpenAI-style messages to Gemini content format
        contents = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")

            if role == "system":
                # System prompts handled via config
                continue
            elif role == "user":
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part(text=content)]
                    )
                )
            elif role == "assistant":
                contents.append(
                    types.Content(
                        role="model",
                        parts=[types.Part(text=content)]
                    )
                )

        config = types.GenerateContentConfig(
            temperature=temperature,
            max_output_tokens=max_tokens,
            system_instruction=system_prompt,
        )

        response = self.client.models.generate_content(
            model=self.generation_model,
            contents=contents,
            config=config,
        )

        return response.text
