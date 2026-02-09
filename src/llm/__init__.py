"""LLM client module.

Supports multiple LLM providers:
- OpenRouter (default): OpenAI-compatible API
- Vertex AI: Google Cloud native API
"""

from src.llm.base_client import BaseLLMClient
from src.llm.gemini_client import GeminiClient
from src.llm.openrouter_client import OpenRouterClient
from src.llm.vertexai_client import VertexAIClient

__all__ = [
    'BaseLLMClient',
    'GeminiClient',
    'OpenRouterClient',
    'VertexAIClient',
]
