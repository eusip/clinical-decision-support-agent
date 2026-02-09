"""Integration tests for Chat API using real API calls."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app


class TestChatAPI:
    """End-to-end tests for chat flow with real LLM calls."""

    @pytest.fixture
    def client(self):
        """Create test client with real dependencies."""
        app = create_app()
        return TestClient(app)

    def test_chat_conversation_flow(self, client):
        """Test complete chat conversation flow with real LLM."""
        session_id = "integration-test-session"

        # First message
        response = client.post(
            "/chat",
            json={"session_id": session_id, "message": "What are NG12 guidelines?"},
        )
        assert response.status_code == 200, f"Error: {response.text}"
        first_response = response.json()
        assert first_response["session_id"] == session_id
        assert len(first_response["response"]) > 0
        print(f"\nChat response 1: {first_response['response'][:200]}...")

        # Follow-up message
        response = client.post(
            "/chat",
            json={"session_id": session_id, "message": "Tell me more about lung cancer referrals"},
        )
        assert response.status_code == 200, f"Error: {response.text}"
        second_response = response.json()
        assert second_response["session_id"] == session_id
        assert len(second_response["response"]) > 0

        # Check history
        response = client.get(f"/chat/{session_id}/history")
        assert response.status_code == 200
        history = response.json()
        assert len(history) == 4  # 2 user messages + 2 assistant responses

    def test_multiple_sessions(self, client):
        """Test multiple independent chat sessions."""
        # Session 1
        response1 = client.post(
            "/chat",
            json={"session_id": "session-1", "message": "Hello"},
        )

        # Session 2
        response2 = client.post(
            "/chat",
            json={"session_id": "session-2", "message": "Hi there"},
        )

        assert response1.status_code == 200
        assert response2.status_code == 200

        # Verify separate histories
        history1 = client.get("/chat/session-1/history").json()
        history2 = client.get("/chat/session-2/history").json()

        assert len(history1) == 2
        assert len(history2) == 2

    def test_chat_with_citations(self, client):
        """Test that chat responses include citations from real RAG."""
        response = client.post(
            "/chat",
            json={"session_id": "citation-test", "message": "What are the criteria for urgent referral?"},
        )

        assert response.status_code == 200, f"Error: {response.text}"
        data = response.json()
        assert "citations" in data
        assert "response" in data
        print(f"\nCitations received: {len(data['citations'])}")
        if data['citations']:
            print(f"First citation: {data['citations'][0]}")

    def test_clear_session(self, client):
        """Test clearing a chat session."""
        session_id = "clear-test-session"

        # Send message
        client.post("/chat", json={"session_id": session_id, "message": "Hello"})

        # Verify history exists
        response = client.get(f"/chat/{session_id}/history")
        assert len(response.json()) > 0

        # Clear session
        response = client.delete(f"/chat/{session_id}")
        assert response.status_code == 200
        assert response.json()["status"] == "deleted"

        # Verify history is cleared
        response = client.get(f"/chat/{session_id}/history")
        assert response.json() == []

    def test_chat_new_session(self, client):
        """Test chat with new session ID."""
        response = client.post(
            "/chat",
            json={"session_id": "brand-new-session", "message": "Hello"},
        )

        assert response.status_code == 200
        assert response.json()["session_id"] == "brand-new-session"
