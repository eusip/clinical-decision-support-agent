"""Pydantic models for data structures."""

from datetime import datetime
from enum import Enum
from typing import List, Optional

from pydantic import BaseModel, Field


class RiskLevel(str, Enum):
    """Risk assessment levels per NG12 guidelines."""

    URGENT_REFERRAL = "Urgent Referral"
    URGENT_INVESTIGATION = "Urgent Investigation"
    ROUTINE = "Routine"
    INSUFFICIENT_INFO = "Insufficient Info"


class Patient(BaseModel):
    """Patient record from JSON data."""

    patient_id: str = Field(..., description="Unique patient identifier")
    name: str = Field(..., description="Patient full name")
    age: int = Field(..., ge=0, le=150, description="Patient age in years")
    gender: str = Field(..., description="Patient gender (Male/Female)")
    smoking_history: str = Field(
        ..., description="Smoking history (e.g., 'Current Smoker', 'Never Smoked')"
    )
    symptoms: List[str] = Field(default_factory=list, description="List of symptoms")
    symptom_duration_days: int = Field(..., ge=0, description="Duration of symptoms in days")


class Citation(BaseModel):
    """Guideline reference citation."""

    source: str = Field(default="NG12", description="Guideline source")
    page: int = Field(..., ge=1, description="Page number in PDF")
    chunk_id: str = Field(..., description="Vector store chunk identifier")
    excerpt: str = Field(..., description="Relevant text excerpt")


class AssessmentOutput(BaseModel):
    """Structured assessment output from LLM."""

    assessment: str = Field(
        ...,
        description="Clear statement of what the patient needs (e.g., 'Urgent referral for suspected lung cancer')"
    )
    citation: List[Citation] = Field(
        default_factory=list,
        description="List of NG12 guideline citations supporting the assessment"
    )


class StructuredAssessmentResponse(BaseModel):
    """Complete structured response from assessment LLM call."""

    output: AssessmentOutput = Field(
        ...,
        description="The assessment output with citations"
    )
    risk_level: RiskLevel = Field(
        ...,
        description="Binary risk classification - must be either 'Urgent Referral' or 'Urgent Investigation'"
    )
    reasoning: str = Field(
        ...,
        description="Clinical reasoning explaining how the NG12 guidelines were applied to this patient"
    )


class RiskAssessment(BaseModel):
    """Risk assessment output structure - matches technical requirements."""

    patient_id: str = Field(..., description="Patient identifier")
    risk_level: RiskLevel = Field(..., description="Binary risk classification")
    reasoning: str = Field(..., description="Clinical reasoning explanation")
    output: AssessmentOutput = Field(..., description="Assessment with citations")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score")


class ChatMessage(BaseModel):
    """Individual chat message."""

    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str = Field(..., description="Message content")
    citations: Optional[List[Citation]] = Field(default=None)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ChatSession(BaseModel):
    """Chat session container."""

    session_id: str = Field(..., description="Unique session identifier")
    messages: List[ChatMessage] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)

    def add_message(self, role: str, content: str, citations: Optional[List[Citation]] = None) -> None:
        """Add a message to the session."""
        self.messages.append(ChatMessage(role=role, content=content, citations=citations))

    def get_history(self, limit: int = 10) -> List[ChatMessage]:
        """Get recent message history."""
        return self.messages[-limit:]


class ChatRequest(BaseModel):
    """Chat API request payload."""

    session_id: str = Field(..., description="Session identifier")
    message: str = Field(..., description="User message")
    top_k: Optional[int] = Field(default=7, ge=1, le=20, description="Number of chunks to retrieve")


class ChatResponse(BaseModel):
    """Chat API response payload."""

    session_id: str = Field(..., description="Session identifier")
    answer: str = Field(..., description="Assistant response")
    citations: List[Citation] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    """Chunk of document text with metadata."""

    text: str = Field(..., description="Chunk text content")
    page_number: int = Field(..., ge=1, description="Source page number")
    chunk_id: str = Field(..., description="Unique chunk identifier")
    metadata: dict = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """Chunk retrieved from vector store with similarity score."""

    text: str = Field(..., description="Chunk text content")
    page_number: int = Field(..., ge=1, description="Source page number")
    chunk_id: str = Field(..., description="Chunk identifier")
    score: float = Field(..., ge=0.0, le=1.0, description="Similarity score")
    metadata: dict = Field(default_factory=dict, description="Chunk metadata")


class RAGResult(BaseModel):
    """RAG pipeline output."""

    answer: str = Field(..., description="Generated answer")
    citations: List[Citation] = Field(default_factory=list)
    chunks_used: List[RetrievedChunk] = Field(default_factory=list)
