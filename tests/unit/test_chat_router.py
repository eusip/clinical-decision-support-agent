"""Unit tests for Chat Router."""

from unittest.mock import patch

import pytest


class TestChatRouter:
    """Tests for Chat Router."""

    def test_chat_send_message(self, test_app, mock_gemini_client):
        """Test POST /chat endpoint."""
        with patch("src.api.routers.chat.GeminiClient", return_value=mock_gemini_client):
            response = test_app.post(
                "/chat",
                json={"session_id": "test-session", "message": "What are NG12 guidelines?"},
            )

            assert response.status_code == 200
            data = response.json()
            assert data["session_id"] == "test-session"
            assert "response" in data
            assert "citations" in data

    def test_chat_get_history(self, test_app, mock_gemini_client):
        """Test GET /chat/{session_id}/history endpoint."""
        # First send a message
        with patch("src.api.routers.chat.GeminiClient", return_value=mock_gemini_client):
            test_app.post(
                "/chat",
                json={"session_id": "history-test", "message": "Hello"},
            )

            # Get history
            response = test_app.get("/chat/history-test/history")

            assert response.status_code == 200
            history = response.json()
            assert len(history) > 0

    def test_chat_clear_session(self, test_app, mock_gemini_client):
        """Test DELETE /chat/{session_id} endpoint."""
        with patch("src.api.routers.chat.GeminiClient", return_value=mock_gemini_client):
            # Send a message first
            test_app.post(
                "/chat",
                json={"session_id": "clear-test", "message": "Hello"},
            )

            # Clear session
            response = test_app.delete("/chat/clear-test")

            assert response.status_code == 200
            assert response.json()["status"] == "deleted"

    def test_chat_new_session(self, test_app, mock_gemini_client):
        """Test chat with new session ID."""
        with patch("src.api.routers.chat.GeminiClient", return_value=mock_gemini_client):
            response = test_app.post(
                "/chat",
                json={"session_id": "brand-new-session", "message": "Hello"},
            )

            assert response.status_code == 200
            assert response.json()["session_id"] == "brand-new-session"
