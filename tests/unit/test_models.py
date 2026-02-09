"""Unit tests for Pydantic data models."""

import pytest
from pydantic import ValidationError

from src.data.models import (
    AssessmentOutput,
    Citation,
    Patient,
    RiskAssessment,
    RiskLevel,
    ChatMessage,
    ChatSession,
    ChatRequest,
    ChatResponse,
    DocumentChunk,
    RetrievedChunk,
    RAGResult,
)


class TestPatient:
    """Tests for Patient model."""

    def test_valid_patient_creation(self):
        """Test creating a valid patient."""
        patient = Patient(
            patient_id="PT-101",
            name="John Doe",
            age=55,
            gender="Male",
            smoking_history="Current Smoker",
            symptoms=["cough", "fatigue"],
            symptom_duration_days=14,
        )

        assert patient.patient_id == "PT-101"
        assert patient.name == "John Doe"
        assert patient.age == 55
        assert patient.gender == "Male"
        assert patient.smoking_history == "Current Smoker"
        assert patient.symptoms == ["cough", "fatigue"]
        assert patient.symptom_duration_days == 14

    def test_patient_with_empty_symptoms(self):
        """Test patient with empty symptoms list."""
        patient = Patient(
            patient_id="PT-102",
            name="Jane Smith",
            age=30,
            gender="Female",
            smoking_history="Never Smoked",
            symptoms=[],
            symptom_duration_days=0,
        )

        assert patient.symptoms == []

    def test_patient_age_validation(self):
        """Test age validation constraints."""
        # Valid ages
        Patient(
            patient_id="PT-001",
            name="Test",
            age=0,
            gender="Male",
            smoking_history="Never",
            symptoms=[],
            symptom_duration_days=0,
        )
        Patient(
            patient_id="PT-002",
            name="Test",
            age=150,
            gender="Female",
            smoking_history="Never",
            symptoms=[],
            symptom_duration_days=0,
        )

        # Invalid: negative age
        with pytest.raises(ValidationError) as exc_info:
            Patient(
                patient_id="PT-003",
                name="Test",
                age=-1,
                gender="Male",
                smoking_history="Never",
                symptoms=[],
                symptom_duration_days=0,
            )
        assert "age" in str(exc_info.value)

        # Invalid: age too high
        with pytest.raises(ValidationError) as exc_info:
            Patient(
                patient_id="PT-004",
                name="Test",
                age=151,
                gender="Female",
                smoking_history="Never",
                symptoms=[],
                symptom_duration_days=0,
            )
        assert "age" in str(exc_info.value)

    def test_patient_symptom_duration_validation(self):
        """Test symptom duration validation."""
        # Valid: zero duration
        Patient(
            patient_id="PT-005",
            name="Test",
            age=50,
            gender="Male",
            smoking_history="Never",
            symptoms=["cough"],
            symptom_duration_days=0,
        )

        # Invalid: negative duration
        with pytest.raises(ValidationError) as exc_info:
            Patient(
                patient_id="PT-006",
                name="Test",
                age=50,
                gender="Female",
                smoking_history="Never",
                symptoms=["cough"],
                symptom_duration_days=-1,
            )
        assert "symptom_duration_days" in str(exc_info.value)


class TestRiskLevel:
    """Tests for RiskLevel enum - 4 possible values."""

    def test_risk_level_values(self):
        """Test risk level enum values (all 4 options)."""
        assert RiskLevel.URGENT_REFERRAL == "Urgent Referral"
        assert RiskLevel.URGENT_INVESTIGATION == "Urgent Investigation"
        assert RiskLevel.ROUTINE == "Routine"
        assert RiskLevel.INSUFFICIENT_INFO == "Insufficient Info"
        # Verify all 4 values exist
        assert len(list(RiskLevel)) == 4

    def test_risk_level_from_string(self):
        """Test creating RiskLevel from string."""
        assert RiskLevel("Urgent Referral") == RiskLevel.URGENT_REFERRAL
        assert RiskLevel("Urgent Investigation") == RiskLevel.URGENT_INVESTIGATION
        assert RiskLevel("Routine") == RiskLevel.ROUTINE
        assert RiskLevel("Insufficient Info") == RiskLevel.INSUFFICIENT_INFO


class TestCitation:
    """Tests for Citation model."""

    def test_valid_citation(self):
        """Test creating a valid citation."""
        citation = Citation(
            source="NG12 > Recommendations by Site",
            page=10,
            chunk_id="ng12_0010_0001",
            excerpt="Refer people using a suspected cancer pathway",
        )

        assert citation.source == "NG12 > Recommendations by Site"
        assert citation.page == 10
        assert citation.chunk_id == "ng12_0010_0001"
        assert "Refer people" in citation.excerpt

    def test_citation_page_validation(self):
        """Test page number validation."""
        # Valid: page 1
        Citation(source="NG12", page=1, chunk_id="test", excerpt="test")

        # Invalid: page 0
        with pytest.raises(ValidationError) as exc_info:
            Citation(source="NG12", page=0, chunk_id="test", excerpt="test")
        assert "page" in str(exc_info.value)

        # Invalid: negative page
        with pytest.raises(ValidationError) as exc_info:
            Citation(source="NG12", page=-1, chunk_id="test", excerpt="test")
        assert "page" in str(exc_info.value)


class TestRiskAssessment:
    """Tests for RiskAssessment model."""

    def test_valid_risk_assessment(self):
        """Test creating a valid risk assessment with new structure."""
        from src.data.models import AssessmentOutput

        assessment = RiskAssessment(
            patient_id="PT-101",
            risk_level=RiskLevel.URGENT_REFERRAL,
            reasoning="Patient meets criteria for urgent referral",
            output=AssessmentOutput(
                assessment="Urgent referral for suspected lung cancer",
                citation=[
                    Citation(
                        source="NG12",
                        page=10,
                        chunk_id="ng12_0010_0001",
                        excerpt="Refer people aged 40+ with haemoptysis",
                    )
                ],
            ),
            confidence=0.85,
        )

        assert assessment.patient_id == "PT-101"
        assert assessment.risk_level == RiskLevel.URGENT_REFERRAL
        assert assessment.confidence == 0.85
        assert len(assessment.output.citation) == 1
        assert assessment.output.assessment == "Urgent referral for suspected lung cancer"

    def test_risk_assessment_confidence_validation(self):
        """Test confidence score validation."""
        from src.data.models import AssessmentOutput

        # Valid: confidence 0
        RiskAssessment(
            patient_id="PT-101",
            risk_level=RiskLevel.URGENT_INVESTIGATION,
            reasoning="test",
            output=AssessmentOutput(assessment="test", citation=[]),
            confidence=0.0,
        )

        # Valid: confidence 1
        RiskAssessment(
            patient_id="PT-101",
            risk_level=RiskLevel.URGENT_INVESTIGATION,
            reasoning="test",
            output=AssessmentOutput(assessment="test", citation=[]),
            confidence=1.0,
        )

        # Invalid: negative confidence
        with pytest.raises(ValidationError) as exc_info:
            RiskAssessment(
                patient_id="PT-101",
                risk_level=RiskLevel.URGENT_INVESTIGATION,
                reasoning="test",
                output=AssessmentOutput(assessment="test", citation=[]),
                confidence=-0.1,
            )
        assert "confidence" in str(exc_info.value)

        # Invalid: confidence > 1
        with pytest.raises(ValidationError) as exc_info:
            RiskAssessment(
                patient_id="PT-101",
                risk_level=RiskLevel.URGENT_INVESTIGATION,
                reasoning="test",
                output=AssessmentOutput(assessment="test", citation=[]),
                confidence=1.1,
            )
        assert "confidence" in str(exc_info.value)


class TestChatMessage:
    """Tests for ChatMessage model."""

    def test_valid_chat_message(self):
        """Test creating a valid chat message."""
        message = ChatMessage(role="user", content="What are the symptoms of lung cancer?")

        assert message.role == "user"
        assert message.content == "What are the symptoms of lung cancer?"
        assert message.citations is None
        assert message.timestamp is not None

    def test_chat_message_role_validation(self):
        """Test role validation."""
        # Valid roles
        ChatMessage(role="user", content="test")
        ChatMessage(role="assistant", content="test")
        ChatMessage(role="system", content="test")

        # Invalid role
        with pytest.raises(ValidationError) as exc_info:
            ChatMessage(role="invalid", content="test")
        assert "role" in str(exc_info.value)


class TestChatSession:
    """Tests for ChatSession model."""

    def test_chat_session_creation(self):
        """Test creating a chat session."""
        session = ChatSession(session_id="test-session-001")

        assert session.session_id == "test-session-001"
        assert session.messages == []
        assert session.created_at is not None

    def test_add_message(self):
        """Test adding messages to session."""
        session = ChatSession(session_id="test-session-001")

        session.add_message(role="user", content="Hello")
        session.add_message(role="assistant", content="Hi there")

        assert len(session.messages) == 2
        assert session.messages[0].role == "user"
        assert session.messages[1].role == "assistant"

    def test_get_history(self):
        """Test getting message history."""
        session = ChatSession(session_id="test-session-001")

        # Add 15 messages
        for i in range(15):
            session.add_message(role="user" if i % 2 == 0 else "assistant", content=f"Message {i}")

        # Get last 10 (default limit)
        history = session.get_history()
        assert len(history) == 10

        # Get last 5
        history = session.get_history(limit=5)
        assert len(history) == 5


class TestChatRequest:
    """Tests for ChatRequest model."""

    def test_valid_chat_request(self):
        """Test creating a valid chat request."""
        request = ChatRequest(session_id="test-session", message="What are NG12 guidelines?")

        assert request.session_id == "test-session"
        assert request.message == "What are NG12 guidelines?"


class TestChatResponse:
    """Tests for ChatResponse model."""

    def test_valid_chat_response(self):
        """Test creating a valid chat response."""
        response = ChatResponse(
            session_id="test-session",
            response="NG12 guidelines are for cancer recognition and referral.",
            citations=[Citation(source="NG12", page=1, chunk_id="test", excerpt="test")],
        )

        assert response.session_id == "test-session"
        assert "NG12 guidelines" in response.response
        assert len(response.citations) == 1


class TestDocumentChunk:
    """Tests for DocumentChunk model."""

    def test_valid_document_chunk(self):
        """Test creating a valid document chunk."""
        chunk = DocumentChunk(
            text="Test chunk content",
            page_number=10,
            chunk_id="ng12_0010_0001",
            metadata={"section": "Recommendations by Site"},
        )

        assert chunk.text == "Test chunk content"
        assert chunk.page_number == 10
        assert chunk.chunk_id == "ng12_0010_0001"
        assert chunk.metadata["section"] == "Recommendations by Site"

    def test_document_chunk_page_validation(self):
        """Test page number validation."""
        # Invalid: page 0
        with pytest.raises(ValidationError) as exc_info:
            DocumentChunk(text="test", page_number=0, chunk_id="test", metadata={})
        assert "page_number" in str(exc_info.value)


class TestRetrievedChunk:
    """Tests for RetrievedChunk model."""

    def test_valid_retrieved_chunk(self):
        """Test creating a valid retrieved chunk."""
        chunk = RetrievedChunk(
            text="Retrieved content",
            page_number=10,
            chunk_id="ng12_0010_0001",
            score=0.95,
            metadata={"section": "Test"},
        )

        assert chunk.text == "Retrieved content"
        assert chunk.score == 0.95
        assert chunk.metadata["section"] == "Test"

    def test_retrieved_chunk_score_validation(self):
        """Test similarity score validation."""
        # Valid scores
        RetrievedChunk(text="test", page_number=1, chunk_id="test", score=0.0, metadata={})
        RetrievedChunk(text="test", page_number=1, chunk_id="test", score=1.0, metadata={})
        RetrievedChunk(text="test", page_number=1, chunk_id="test", score=0.5, metadata={})

        # Invalid: negative score
        with pytest.raises(ValidationError) as exc_info:
            RetrievedChunk(text="test", page_number=1, chunk_id="test", score=-0.1, metadata={})
        assert "score" in str(exc_info.value)

        # Invalid: score > 1
        with pytest.raises(ValidationError) as exc_info:
            RetrievedChunk(text="test", page_number=1, chunk_id="test", score=1.1, metadata={})
        assert "score" in str(exc_info.value)


class TestRAGResult:
    """Tests for RAGResult model."""

    def test_valid_rag_result(self):
        """Test creating a valid RAG result."""
        result = RAGResult(
            answer="Test answer",
            citations=[Citation(source="NG12", page=10, chunk_id="test", excerpt="test")],
            chunks_used=[
                RetrievedChunk(
                    text="test",
                    page_number=10,
                    chunk_id="test",
                    score=0.9,
                    metadata={},
                )
            ],
        )

        assert result.answer == "Test answer"
        assert len(result.citations) == 1
        assert len(result.chunks_used) == 1
