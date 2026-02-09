"""Pytest configuration and fixtures for Clinical Decision Support Agent tests."""

import json
import os
import tempfile
from pathlib import Path
from typing import Generator, List
from unittest.mock import MagicMock, patch

import pytest


# Get the actual API key from environment for all tests
REAL_API_KEY = os.getenv("OPENROUTER_API_KEY", "")


@pytest.fixture
def mock_settings():
    """Return mock settings for testing."""
    from src.config import Settings

    return Settings(
        openrouter_api_key=REAL_API_KEY or "fallback-key",
        openrouter_model="google/gemini-2.5-flash",
        embedding_model="google/gemini-embedding-001",
        chroma_persist_dir="./test_chroma_db",
        chroma_collection_name="test_ng12_guidelines",
        patients_file="./test_data/patients.json",
        pdf_path="./test_data/test.pdf",
        api_host="0.0.0.0",
        api_port=8000,
        gradio_port=7860,
        log_level="INFO",
    )


@pytest.fixture
def mock_gemini_client():
    """Return mocked GeminiClient with canned responses."""
    client = MagicMock()

    # Mock embed method to return predictable embeddings
    def mock_embed(texts: List[str]) -> List[List[float]]:
        # Return 3072-dimensional zero vectors (same as Gemini embeddings)
        return [[0.0] * 3072 for _ in texts]

    client.embed = mock_embed

    # Mock generate method
    def mock_generate(prompt: str, temperature: float = 0.1, max_tokens=None) -> str:
        return """{"answer": "Test response", "citations": [{"page": 10, "excerpt": "Test excerpt"}]}"""

    client.generate = mock_generate

    # Mock generate_chat method
    def mock_generate_chat(messages, system_prompt, temperature=0.1, max_tokens=None) -> str:
        return "Test chat response"

    client.generate_chat = mock_generate_chat

    # Mock generate_with_grounding method
    def mock_generate_with_grounding(query, context, system_prompt, temperature=0.1) -> str:
        return "Test grounded response"

    client.generate_with_grounding = mock_generate_with_grounding

    return client


@pytest.fixture
def sample_patient_data():
    """Return sample patient data as dict."""
    return {
        "patient_id": "PT-TEST-001",
        "name": "Test Patient",
        "age": 55,
        "gender": "Male",
        "smoking_history": "Current Smoker",
        "symptoms": ["unexplained hemoptysis", "fatigue"],
        "symptom_duration_days": 14,
    }


@pytest.fixture
def sample_patient(sample_patient_data):
    """Return sample Patient model."""
    from src.data.models import Patient

    return Patient(**sample_patient_data)


@pytest.fixture
def temp_patients_file(tmp_path: Path) -> Generator[Path, None, None]:
    """Create a temporary patients.json file."""
    patients_data = [
        {
            "patient_id": "PT-TEST-001",
            "name": "Test Patient One",
            "age": 55,
            "gender": "Male",
            "smoking_history": "Current Smoker",
            "symptoms": ["unexplained hemoptysis"],
            "symptom_duration_days": 14,
        },
        {
            "patient_id": "PT-TEST-002",
            "name": "Test Patient Two",
            "age": 30,
            "gender": "Female",
            "smoking_history": "Never Smoked",
            "symptoms": ["persistent cough"],
            "symptom_duration_days": 7,
        },
    ]

    test_data_dir = tmp_path / "test_data"
    test_data_dir.mkdir()
    patients_file = test_data_dir / "patients.json"

    with open(patients_file, "w") as f:
        json.dump(patients_data, f)

    yield patients_file


@pytest.fixture
def temp_vector_store(tmp_path: Path):
    """Create a temporary vector store for testing."""
    from src.rag.vector_store import VectorStore

    store_dir = tmp_path / "test_chroma_db"
    store = VectorStore(store_dir, "test_collection")

    yield store

    # Cleanup
    if store_dir.exists():
        import shutil

        shutil.rmtree(store_dir)


@pytest.fixture
def mock_pdf_pages():
    """Return mock PDF pages for testing."""
    from src.ingest.pdf_parser import Page

    return [
        Page(
            page_number=1,
            text="This is the title page of the NG12 guidelines.",
            tables=[],
        ),
        Page(
            page_number=10,
            text="""## Recommendations by Site

1.1.1 Refer people using a suspected cancer pathway referral for lung cancer if they:
• have chest X-ray findings that suggest lung cancer or
• are aged 40 and over with unexplained haemoptysis.

| Symptom | Age | Action |
|---------|-----|--------|
| Haemoptysis | 40+ | Urgent referral |
""",
            tables=[
                "| Symptom | Age | Action |\n| --- | --- | --- |\n| Haemoptysis | 40+ | Urgent referral |"
            ],
        ),
        Page(
            page_number=45,
            text="""## Recommendations by Symptom

Haemoptysis (unexplained), 40 and over | Lung | Refer people using a suspected cancer pathway referral.

Additional symptoms to consider for lung cancer screening.
""",
            tables=[],
        ),
    ]


@pytest.fixture
def sample_document_chunks():
    """Return sample document chunks for testing."""
    from src.ingest.chunker import DocumentChunk

    return [
        DocumentChunk(
            text="Refer people using a suspected cancer pathway referral for lung cancer.",
            page_number=10,
            chunk_id="ng12_0010_0001",
            metadata={
                "page_number": 10,
                "section": "Recommendations by Site",
                "subsection": "",
                "section_type": "clinical",
                "has_table": False,
                "chunk_index": 0,
            },
        ),
        DocumentChunk(
            text="Haemoptysis (unexplained), 40 and over | Lung | Refer using suspected cancer pathway.",
            page_number=45,
            chunk_id="ng12_0045_0001",
            metadata={
                "page_number": 45,
                "section": "Recommendations by Symptom",
                "subsection": "",
                "section_type": "clinical",
                "has_table": False,
                "chunk_index": 0,
            },
        ),
    ]


@pytest.fixture
def mock_environment_variables(monkeypatch):
    """Ensure OPENROUTER_API_KEY is available for tests.

    Tests will use the real API key from environment.
    No mocking needed if the real key is available.
    """
    # Ensure the real API key is preserved
    import os
    real_key = os.getenv("OPENROUTER_API_KEY")
    if not real_key:
        pytest.skip("OPENROUTER_API_KEY environment variable not set")


@pytest.fixture
def test_app(mock_gemini_client):
    """Create FastAPI test app with mocked dependencies."""
    from fastapi.testclient import TestClient
    from src.api.main import create_app
    from src.config import get_settings

    app = create_app()

    # Override settings
    original_settings = get_settings()

    with patch("src.api.routers.assessment.GeminiClient", return_value=mock_gemini_client):
        with patch("src.api.routers.chat.GeminiClient", return_value=mock_gemini_client):
            client = TestClient(app)
            yield client
