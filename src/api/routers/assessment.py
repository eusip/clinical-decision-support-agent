"""Assessment router for risk assessment endpoint."""

import json
from fastapi import APIRouter, HTTPException

from src.config import get_settings
from src.data.models import (
    RiskAssessment,
    RiskLevel,
    StructuredAssessmentResponse,
    AssessmentOutput,
    Citation,
)
from src.data.patient_service import PatientService
from src.llm.gemini_client import GeminiClient
from src.rag.pipeline import RAGPipeline
from src.rag.vector_store import VectorStore

router = APIRouter(prefix="/assess", tags=["assessment"])


@router.get("/patients")
async def get_patients() -> dict:
    """Get list of all patients.

    Returns:
        Dict with list of patients
    """
    settings = get_settings()
    patient_service = PatientService(settings.patients_path)
    patients = patient_service.list_patients()

    return {
        "patients": [
            {
                "patient_id": p.patient_id,
                "name": p.name,
                "age": p.age,
                "gender": p.gender,
            }
            for p in patients
        ]
    }


# System prompt for structured risk assessment
ASSESSMENT_SYSTEM_PROMPT = """You are a clinical decision support assistant specializing in cancer referral guidelines.

Your task is to evaluate the patient against the NICE NG12 "Suspected cancer: recognition and referral" guidelines.

You must respond with a JSON object matching this exact structure:

{
    "output": {
        "assessment": "Clear statement of what the patient needs (e.g., 'Urgent referral for suspected lung cancer due to unexplained hemoptysis in patient age 40+')",
        "citation": [
            {
                "source": "NG12 > Section Name > Subsection",
                "page": 10,
                "chunk_id": "ng12_0010_0001",
                "excerpt": "Relevant guideline text supporting the assessment"
            }
        ]
    },
    "risk_level": "Urgent Referral",
    "reasoning": "Detailed clinical reasoning explaining how the NG12 guidelines were applied to this patient. Explain your clinical logic."
}

CRITICAL RULES:
1. risk_level MUST be exactly one of: "Urgent Referral", "Urgent Investigation", "Routine", or "Insufficient Info"
2. Choose "Urgent Referral" if patient meets criteria for immediate suspected cancer pathway referral
3. Choose "Urgent Investigation" if further tests are needed before referral (e.g., chest X-ray before referral)
4. Choose "Routine" if standard care pathway is appropriate (patient doesn't meet urgent criteria)
5. Choose "Insufficient Info" if not enough information is available to make an assessment
6. Include specific NG12 section names and page numbers in the citation field
7. The reasoning field must NOT contain citations or references - put all citations in the output.citation field only
8. Assessment should be a concise, actionable statement
9. Keep citations separate from reasoning - reasoning explains the logic, citation provides the evidence

Consider:
- Age thresholds for symptoms (many symptoms have age 40+ cutoffs)
- Symptom duration and severity
- Red flag symptoms (e.g., hemoptysis, iron-deficiency anemia)
- Patient risk factors (smoking history)"""


@router.post("/{patient_id}", response_model=RiskAssessment)
async def assess_patient(patient_id: str) -> RiskAssessment:
    """Assess cancer risk for a patient.

    Args:
        patient_id: Patient identifier (e.g., "PT-101")

    Returns:
        Risk assessment with structured output and reasoning

    Raises:
        HTTPException: If patient not found or assessment fails
    """
    settings = get_settings()

    # 1. Fetch patient
    patient_service = PatientService(settings.patients_path)
    patient = patient_service.get_patient(patient_id)

    if not patient:
        raise HTTPException(status_code=404, detail=f"Patient {patient_id} not found")

    # 2. Build query from patient data
    symptom_list = ", ".join(patient.symptoms)
    query = f"""Patient: {patient.age}-year-old {patient.gender}
Smoking: {patient.smoking_history}
Symptoms ({patient.symptom_duration_days} days): {symptom_list}

What is the appropriate referral pathway according to NG12 guidelines?"""

    # 3. Initialize RAG pipeline
    store = VectorStore(settings.chroma_path, settings.chroma_collection_name)
    client = GeminiClient(settings.openrouter_api_key)
    pipeline = RAGPipeline(store, client)

    # 4. Call RAG pipeline with structured prompt
    try:
        result = pipeline.query(
            query=query,
            system_prompt=ASSESSMENT_SYSTEM_PROMPT,
            top_k=7,
            temperature=0.1,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Assessment failed: {str(e)}")

    # 5. Parse structured response
    try:
        structured_response = _parse_structured_response(result.answer, result.citations)
    except Exception as e:
        # Fallback: create a basic response if parsing fails
        structured_response = StructuredAssessmentResponse(
            output=AssessmentOutput(
                assessment=result.answer[:200],
                citation=result.citations,
            ),
            risk_level=RiskLevel.URGENT_INVESTIGATION,
            reasoning="Assessment generated. Please review the output for details.",
        )

    # 6. Build RiskAssessment response
    confidence = 0.9 if len(structured_response.output.citation) >= 2 else 0.7

    # Ensure reasoning doesn't contain citation markers
    reasoning = structured_response.reasoning
    # Remove common citation patterns like [NG12 > ..., p.X] from reasoning
    import re
    reasoning = re.sub(r'\[NG12[^\]]*\]', '', reasoning).strip()

    return RiskAssessment(
        patient_id=patient_id,
        risk_level=structured_response.risk_level,
        reasoning=reasoning,
        output=structured_response.output,
        confidence=confidence,
    )


def _parse_structured_response(
    answer: str, fallback_citations: list
) -> StructuredAssessmentResponse:
    """Parse LLM response into structured format.

    Args:
        answer: LLM response text (should be JSON)
        fallback_citations: Citations to use if parsing fails

    Returns:
        StructuredAssessmentResponse object
    """
    import re

    # Try to extract JSON from response
    json_str = answer

    # Look for JSON block if wrapped in markdown
    if "```json" in answer:
        start = answer.find("```json") + 7
        end = answer.find("```", start)
        json_str = answer[start:end].strip()
    elif "```" in answer:
        start = answer.find("```") + 3
        end = answer.find("```", start)
        json_str = answer[start:end].strip()

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        # Try to find JSON object in text
        match = re.search(r'\{.*\}', answer, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                raise ValueError(f"Could not parse JSON from response: {answer[:200]}")
        else:
            raise ValueError(f"No JSON found in response: {answer[:200]}")

    # Extract output fields
    output_data = data.get("output", {})

    # Handle case where assessment contains nested JSON (malformed LLM response)
    assessment_text = output_data.get("assessment", "")
    nested_data = None

    # Check if assessment contains a nested JSON structure
    if "```json" in assessment_text or ("{" in assessment_text and "output" in assessment_text):
        # Try to extract nested JSON
        nested_match = re.search(r'\{.*\}', assessment_text, re.DOTALL)
        if nested_match:
            try:
                nested_data = json.loads(nested_match.group())
                # Use the nested output if available
                if "output" in nested_data:
                    nested_output = nested_data["output"]
                    assessment_text = nested_output.get("assessment", "Assessment completed")
                    # Use nested citation if available
                    if "citation" in nested_output:
                        output_data["citation"] = nested_output["citation"]
                    elif "citations" in nested_output:
                        output_data["citation"] = nested_output["citations"]
                    # Use nested reasoning if main reasoning is missing/default
                    if "reasoning" in nested_data and data.get("reasoning") in [None, "", "See assessment for details"]:
                        data["reasoning"] = nested_data["reasoning"]
                    # Use nested risk_level if main is missing
                    if "risk_level" in nested_data and data.get("risk_level") in [None, ""]:
                        data["risk_level"] = nested_data["risk_level"]
            except json.JSONDecodeError:
                # Clean up markdown and use as-is
                assessment_text = assessment_text.replace("```json", "").replace("```", "").strip()

    # Final fallback for assessment
    if not assessment_text or assessment_text.strip() == "":
        assessment_text = "Assessment completed"

    # Handle both 'citation' (new) and 'citations' (legacy) field names
    citations_data = output_data.get("citation", output_data.get("citations", []))

    # Build Citation objects
    citations = []
    for cit in citations_data:
        citations.append(
            Citation(
                source=cit.get("source") or "NG12",
                page=cit.get("page") or 0,
                chunk_id=cit.get("chunk_id") or "",
                excerpt=cit.get("excerpt") or "",
            )
        )

    # Use fallback citations if none parsed
    if not citations and fallback_citations:
        citations = fallback_citations

    # Parse risk_level - support all 4 values
    risk_level_str = data.get("risk_level", "Insufficient Info")
    risk_level_lower = risk_level_str.lower()
    if "referral" in risk_level_lower:
        risk_level = RiskLevel.URGENT_REFERRAL
    elif "investigation" in risk_level_lower:
        risk_level = RiskLevel.URGENT_INVESTIGATION
    elif "routine" in risk_level_lower:
        risk_level = RiskLevel.ROUTINE
    else:
        risk_level = RiskLevel.INSUFFICIENT_INFO

    # Get reasoning
    reasoning_text = data.get("reasoning", "See assessment for details")

    return StructuredAssessmentResponse(
        output=AssessmentOutput(
            assessment=assessment_text,
            citation=citations,
        ),
        risk_level=risk_level,
        reasoning=reasoning_text,
    )
