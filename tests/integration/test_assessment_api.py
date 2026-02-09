"""Integration tests for Assessment API using real API calls."""

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app


class TestAssessmentAPI:
    """End-to-end tests for assessment flow with real LLM calls."""

    @pytest.fixture
    def client(self):
        """Create test client with real dependencies."""
        app = create_app()
        return TestClient(app)

    def test_health_endpoint(self, client):
        """Test health check endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_get_patients(self, client):
        """Test getting patients list."""
        response = client.get("/assess/patients")
        assert response.status_code == 200
        patients = response.json()["patients"]
        assert len(patients) == 10
        assert patients[0]["patient_id"] == "PT-101"

    def test_full_assessment_flow(self, client):
        """Test complete assessment flow for PT-101 with real LLM."""
        # Assess PT-101 (55yo male with hemoptysis - should be urgent)
        response = client.post("/assess/PT-101")

        assert response.status_code == 200, f"Error: {response.text}"

        assessment = response.json()
        assert assessment["patient_id"] == "PT-101"
        # All 4 possible risk levels
        assert assessment["risk_level"] in [
            "Urgent Referral",
            "Urgent Investigation",
            "Routine",
            "Insufficient Info",
        ]
        assert len(assessment["reasoning"]) > 0
        assert assessment["confidence"] > 0
        # Citation is now inside output field (singular)
        assert "output" in assessment
        assert len(assessment["output"]["citation"]) > 0

        # PT-101 (55yo male smoker with hemoptysis) should be urgent
        print(f"\nAssessment for PT-101: {assessment['risk_level']}")
        print(f"Reasoning: {assessment['reasoning'][:200]}...")

    def test_assess_patient_not_found(self, client):
        """Test assessment with invalid patient ID."""
        response = client.post("/assess/PT-NONEXISTENT")

        assert response.status_code == 404
        assert "not found" in response.json()["detail"].lower()

    def test_all_patients_assessable(self, client):
        """Test that all patients can be assessed with real LLM."""
        response = client.get("/assess/patients")
        patients = response.json()["patients"]

        for patient in patients:
            response = client.post(f"/assess/{patient['patient_id']}")
            assert response.status_code == 200, (
                f"Failed to assess {patient['patient_id']}: {response.text}"
            )

            assessment = response.json()
            assert "risk_level" in assessment
            assert "reasoning" in assessment
            # Citation is now inside output field (singular)
            assert "output" in assessment
            assert "citation" in assessment["output"]
