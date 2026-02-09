"""Unit tests for Assessment Router."""

from unittest.mock import patch, MagicMock
import pytest
from fastapi.testclient import TestClient


class TestAssessmentRouter:
    """Tests for Assessment Router."""

    def test_get_patients(self, test_app):
        """Test GET /assess/patients endpoint."""
        response = test_app.get("/assess/patients")

        assert response.status_code == 200
        data = response.json()
        assert "patients" in data
        assert len(data["patients"]) == 10  # From patients.json

    def test_assess_patient_success(self, test_app, mock_gemini_client):
        """Test POST /assess/{patient_id} with valid patient."""
        with patch("src.api.routers.assessment.GeminiClient", return_value=mock_gemini_client):
            response = test_app.post("/assess/PT-101")

            assert response.status_code == 200
            data = response.json()
            assert data["patient_id"] == "PT-101"
            assert "risk_level" in data
            assert "reasoning" in data
            assert "output" in data
            # Citation is now inside output (singular)
            assert "citation" in data["output"]

    def test_assess_patient_not_found(self, test_app):
        """Test POST /assess/{patient_id} with invalid patient."""
        response = test_app.post("/assess/PT-NONEXISTENT")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_assess_patient_risk_levels(self, test_app, mock_gemini_client):
        """Test that assessment returns valid risk level (4 options)."""
        # All 4 possible risk levels
        valid_risk_levels = ["Urgent Referral", "Urgent Investigation", "Routine", "Insufficient Info"]

        with patch("src.api.routers.assessment.GeminiClient", return_value=mock_gemini_client):
            response = test_app.post("/assess/PT-101")

            assert response.status_code == 200
            data = response.json()
            assert data["risk_level"] in valid_risk_levels
