"""Unit tests for GeminiClient."""

import json
import os
from unittest.mock import MagicMock, patch

import pytest
import requests

from src.llm.gemini_client import GeminiClient

# Get the actual API key from environment for testing
# All tests use the real OPENROUTER_API_KEY environment variable
REAL_API_KEY = os.getenv("OPENROUTER_API_KEY", "")


class TestGeminiClientInitialization:
    """Tests for GeminiClient initialization."""

    def test_init_with_api_key(self):
        """Test initialization with explicit API key."""
        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)

        assert client.api_key == REAL_API_KEY
        assert client.use_cache is False

    def test_init_without_api_key_raises_error(self):
        """Test that initialization fails without API key."""
        with patch.dict("os.environ", {}, clear=True):
            with pytest.raises(ValueError) as exc_info:
                GeminiClient(use_cache=False)

            assert "API key required" in str(exc_info.value)

    def test_headers_configuration(self):
        """Test that headers are configured correctly."""
        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)

        assert client.headers["Authorization"] == f"Bearer {REAL_API_KEY}"
        assert client.headers["Content-Type"] == "application/json"
        assert client.headers["HTTP-Referer"] == "http://localhost:8000"
        assert client.headers["X-Title"] == "Clinical Decision Support Agent"


class TestGeminiClientEmbed:
    """Tests for embed method."""

    @patch("src.llm.gemini_client.requests.post")
    def test_embed_single_text(self, mock_post):
        """Test embedding a single text."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [{"embedding": [0.1, 0.2, 0.3]}]
        }
        mock_post.return_value = mock_response

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)
        result = client.embed(["Test text"])

        assert len(result) == 1
        assert result[0] == [0.1, 0.2, 0.3]

    @patch("src.llm.gemini_client.requests.post")
    def test_embed_multiple_texts(self, mock_post):
        """Test embedding multiple texts."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "data": [{"embedding": [0.1]}, {"embedding": [0.2]}]
        }
        mock_post.return_value = mock_response

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)
        result = client.embed(["Text 1", "Text 2"])

        assert len(result) == 2

    @patch("src.llm.gemini_client.requests.post")
    def test_embed_api_error(self, mock_post):
        """Test handling of API error."""
        mock_post.side_effect = requests.HTTPError("API Error")

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)

        with pytest.raises(requests.HTTPError):
            client.embed(["Test text"])

    @patch("src.llm.gemini_client.requests.post")
    def test_embed_uses_correct_model(self, mock_post):
        """Test that correct embedding model is used."""
        mock_response = MagicMock()
        mock_response.json.return_value = {"data": [{"embedding": [0.1]}]}
        mock_post.return_value = mock_response

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)
        client.embed(["Test"])

        call_args = mock_post.call_args
        assert call_args[1]["json"]["model"] == "google/gemini-embedding-001"


class TestGeminiClientGenerate:
    """Tests for generate method."""

    @patch("src.llm.gemini_client.requests.post")
    def test_generate_text(self, mock_post):
        """Test text generation."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Generated response"}}]
        }
        mock_post.return_value = mock_response

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)
        result = client.generate("Test prompt")

        assert result == "Generated response"

    @patch("src.llm.gemini_client.requests.post")
    def test_generate_with_temperature(self, mock_post):
        """Test generation with custom temperature."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Response"}}]
        }
        mock_post.return_value = mock_response

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)
        client.generate("Test prompt", temperature=0.5)

        call_args = mock_post.call_args
        assert call_args[1]["json"]["temperature"] == 0.5

    @patch("src.llm.gemini_client.requests.post")
    def test_generate_with_max_tokens(self, mock_post):
        """Test generation with max_tokens."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Response"}}]
        }
        mock_post.return_value = mock_response

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)
        client.generate("Test prompt", max_tokens=100)

        call_args = mock_post.call_args
        assert call_args[1]["json"]["max_tokens"] == 100

    @patch("src.llm.gemini_client.requests.post")
    def test_generate_uses_correct_model(self, mock_post):
        """Test that correct generation model is used."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Response"}}]
        }
        mock_post.return_value = mock_response

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)
        client.generate("Test prompt")

        call_args = mock_post.call_args
        assert call_args[1]["json"]["model"] == "google/gemini-2.5-flash"


class TestGeminiClientGenerateChat:
    """Tests for generate_chat method."""

    @patch("src.llm.gemini_client.requests.post")
    def test_generate_chat_with_history(self, mock_post):
        """Test chat generation with message history."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Chat response"}}]
        }
        mock_post.return_value = mock_response

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there"},
        ]
        result = client.generate_chat(messages, system_prompt="You are a helpful assistant")

        assert result == "Chat response"

        # Verify system prompt is prepended
        call_args = mock_post.call_args
        sent_messages = call_args[1]["json"]["messages"]
        assert sent_messages[0]["role"] == "system"
        assert sent_messages[0]["content"] == "You are a helpful assistant"

    @patch("src.llm.gemini_client.requests.post")
    def test_generate_chat_without_system_prompt(self, mock_post):
        """Test chat generation without system prompt."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Response"}}]
        }
        mock_post.return_value = mock_response

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)
        messages = [{"role": "user", "content": "Hello"}]
        result = client.generate_chat(messages, system_prompt="")

        assert result == "Response"


class TestGeminiClientGenerateWithGrounding:
    """Tests for generate_with_grounding method."""

    @patch("src.llm.gemini_client.requests.post")
    def test_generate_with_grounding(self, mock_post):
        """Test grounded generation with context."""
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "choices": [{"message": {"content": "Grounded response"}}]
        }
        mock_post.return_value = mock_response

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)
        result = client.generate_with_grounding(
            query="What are the symptoms?",
            context="NG12 Guidelines: Cough, fatigue are symptoms...",
            system_prompt="You are a medical assistant",
        )

        assert result == "Grounded response"

        # Verify context is included in prompt
        call_args = mock_post.call_args
        prompt = call_args[1]["json"]["messages"][0]["content"]
        assert "NG12 Guidelines" in prompt
        assert "What are the symptoms?" in prompt


class TestGeminiClientErrorHandling:
    """Tests for error handling."""

    @patch("src.llm.gemini_client.requests.post")
    def test_generate_api_error(self, mock_post):
        """Test handling of API error in generate."""
        mock_post.side_effect = requests.HTTPError("API Error")

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)

        with pytest.raises(requests.HTTPError):
            client.generate("Test prompt")

    @patch("src.llm.gemini_client.requests.post")
    def test_generate_chat_api_error(self, mock_post):
        """Test handling of API error in generate_chat."""
        mock_post.side_effect = requests.HTTPError("API Error")

        client = GeminiClient(api_key=REAL_API_KEY, use_cache=False)

        with pytest.raises(requests.HTTPError):
            client.generate_chat([{"role": "user", "content": "Hello"}], "System prompt")
