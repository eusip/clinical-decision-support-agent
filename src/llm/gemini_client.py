"""Gemini client factory - supports multiple LLM providers.

This module provides a factory for creating LLM clients based on configuration.
Supports both OpenRouter and Google Vertex AI providers.
"""

from typing import Optional

from src.config import LLMProvider, get_settings
from src.llm.base_client import BaseLLMClient
from src.llm.openrouter_client import OpenRouterClient
from src.llm.vertexai_client import VertexAIClient


class GeminiClient:
    """Factory for creating the appropriate LLM client based on configuration.

    Usage:
        # Use factory with default provider from config
        client = GeminiClient()

        # Or explicitly specify provider
        client = GeminiClient(provider="openrouter")
        client = GeminiClient(provider="vertexai")

        # Or import and use clients directly
        from src.llm.openrouter_client import OpenRouterClient
        from src.llm.vertexai_client import VertexAIClient
    """

    def __new__(cls, provider: Optional[str] = None) -> BaseLLMClient:
        """Create LLM client based on provider setting.

        Args:
            provider: 'openrouter', 'vertexai', or None (uses LLM_PROVIDER env var)

        Returns:
            Configured LLM client instance

        Raises:
            ValueError: If provider is unknown or required credentials are missing
        """
        if provider is None:
            settings = get_settings()
            provider = settings.llm_provider.value

        if provider == LLMProvider.VERTEX_AI.value:
            return VertexAIClient()
        elif provider == LLMProvider.OPENROUTER.value:
            return OpenRouterClient()
        else:
            raise ValueError(
                f"Unknown LLM provider: {provider}. "
                f"Use 'openrouter' or 'vertexai'"
            )


# Backwards compatibility - exports for direct imports
__all__ = [
    'GeminiClient',
    'BaseLLMClient',
    'OpenRouterClient',
    'VertexAIClient',
]
