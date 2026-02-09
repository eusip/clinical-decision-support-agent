"""Patient data service for loading and querying patient records."""

import json
from pathlib import Path
from typing import Dict, List, Optional

from src.data.models import Patient


class PatientService:
    """Service for loading and querying patient records from JSON file."""

    def __init__(self, patients_file: Path) -> None:
        """Initialize service and load patients into memory.

        Args:
            patients_file: Path to patients.json file
        """
        self.patients_file = patients_file
        self._patients: Dict[str, Patient] = {}
        self._load_patients()

    def _load_patients(self) -> None:
        """Load patients from JSON file into memory."""
        if not self.patients_file.exists():
            raise FileNotFoundError(f"Patients file not found: {self.patients_file}")

        with open(self.patients_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        for patient_data in data:
            patient = Patient(**patient_data)
            self._patients[patient.patient_id] = patient

    def get_patient(self, patient_id: str) -> Optional[Patient]:
        """Retrieve patient by ID.

        Args:
            patient_id: Patient identifier (e.g., "PT-101")

        Returns:
            Patient object or None if not found
        """
        return self._patients.get(patient_id)

    def list_patients(self) -> List[Patient]:
        """Return list of all patients.

        Returns:
            List of Patient objects
        """
        return list(self._patients.values())

    def patient_exists(self, patient_id: str) -> bool:
        """Check if patient exists.

        Args:
            patient_id: Patient identifier

        Returns:
            True if patient exists
        """
        return patient_id in self._patients
