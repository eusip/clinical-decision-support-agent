"""Unit tests for PatientService."""

import json
from pathlib import Path

import pytest

from src.data.models import Patient
from src.data.patient_service import PatientService


class TestPatientService:
    """Tests for PatientService."""

    def test_load_patients_from_file(self, temp_patients_file):
        """Test loading patients from JSON file."""
        service = PatientService(temp_patients_file)

        # Should load 2 patients
        assert len(service.list_patients()) == 2

    def test_get_existing_patient(self, temp_patients_file):
        """Test retrieving an existing patient."""
        service = PatientService(temp_patients_file)

        patient = service.get_patient("PT-TEST-001")

        assert patient is not None
        assert patient.patient_id == "PT-TEST-001"
        assert patient.name == "Test Patient One"
        assert patient.age == 55
        assert patient.gender == "Male"

    def test_get_nonexistent_patient(self, temp_patients_file):
        """Test retrieving a non-existent patient returns None."""
        service = PatientService(temp_patients_file)

        patient = service.get_patient("PT-NONEXISTENT")

        assert patient is None

    def test_list_all_patients(self, temp_patients_file):
        """Test listing all patients."""
        service = PatientService(temp_patients_file)

        patients = service.list_patients()

        assert len(patients) == 2
        patient_ids = [p.patient_id for p in patients]
        assert "PT-TEST-001" in patient_ids
        assert "PT-TEST-002" in patient_ids

    def test_patient_exists(self, temp_patients_file):
        """Test checking if patient exists."""
        service = PatientService(temp_patients_file)

        assert service.patient_exists("PT-TEST-001") is True
        assert service.patient_exists("PT-TEST-002") is True
        assert service.patient_exists("PT-NONEXISTENT") is False

    def test_file_not_found(self, tmp_path):
        """Test error when patients file doesn't exist."""
        nonexistent_file = tmp_path / "nonexistent.json"

        with pytest.raises(FileNotFoundError) as exc_info:
            PatientService(nonexistent_file)

        assert "not found" in str(exc_info.value).lower()

    def test_patient_data_types(self, temp_patients_file):
        """Test that loaded patients have correct data types."""
        service = PatientService(temp_patients_file)

        patient = service.get_patient("PT-TEST-001")

        assert isinstance(patient, Patient)
        assert isinstance(patient.patient_id, str)
        assert isinstance(patient.age, int)
        assert isinstance(patient.symptoms, list)
        assert isinstance(patient.symptom_duration_days, int)

    def test_symptoms_list(self, temp_patients_file):
        """Test that symptoms are loaded as a list."""
        service = PatientService(temp_patients_file)

        patient1 = service.get_patient("PT-TEST-001")
        patient2 = service.get_patient("PT-TEST-002")

        assert len(patient1.symptoms) == 1
        assert "hemoptysis" in patient1.symptoms[0].lower()

        assert len(patient2.symptoms) == 1
        assert patient2.symptoms[0] == "persistent cough"


class TestPatientServiceEdgeCases:
    """Edge case tests for PatientService."""

    def test_empty_patients_file(self, tmp_path):
        """Test handling of empty patients file."""
        patients_file = tmp_path / "empty_patients.json"
        with open(patients_file, "w") as f:
            json.dump([], f)

        service = PatientService(patients_file)

        assert len(service.list_patients()) == 0
        assert service.get_patient("any-id") is None

    def test_invalid_json(self, tmp_path):
        """Test handling of invalid JSON."""
        patients_file = tmp_path / "invalid.json"
        with open(patients_file, "w") as f:
            f.write("not valid json")

        with pytest.raises(json.JSONDecodeError):
            PatientService(patients_file)

    def test_missing_required_field(self, tmp_path):
        """Test handling of patient data missing required fields."""
        patients_file = tmp_path / "incomplete_patients.json"
        with open(patients_file, "w") as f:
            json.dump([
                {
                    "patient_id": "PT-001",
                    # missing other required fields
                }
            ], f)

        # Should raise validation error when creating Patient model
        with pytest.raises(Exception):
            PatientService(patients_file)
