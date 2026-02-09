#!/usr/bin/env python3
"""Debug script to trace PT-103 assessment."""

import sys
sys.path.insert(0, '/Users/ebenge/repos/clinical-decision-support-agent')

from src.rag.pipeline import RAGPipeline
from src.rag.vector_store import VectorStore
from src.llm.gemini_client import GeminiClient
from src.config import get_settings
from src.data.patient_service import PatientService
from src.api.routers.assessment import ASSESSMENT_SYSTEM_PROMPT, _parse_structured_response
from src.data.models import Citation

settings = get_settings()

# Get patient
patient_service = PatientService(settings.patients_path)
patient = patient_service.get_patient("PT-103")

# Build query
symptom_list = ", ".join(patient.symptoms)
query = f"""Patient: {patient.age}-year-old {patient.gender}
Smoking: {patient.smoking_history}
Symptoms ({patient.symptom_duration_days} days): {symptom_list}

What is the appropriate referral pathway according to NG12 guidelines?"""

print("=== Query ===")
print(query)
print()

# Call RAG
store = VectorStore(settings.chroma_path, settings.chroma_collection_name)
client = GeminiClient(settings.openrouter_api_key)
pipeline = RAGPipeline(store, client)

result = pipeline.query(
    query=query,
    system_prompt=ASSESSMENT_SYSTEM_PROMPT,
    top_k=5,
    temperature=0.1,
)

print("=== Raw LLM Answer ===")
print(result.answer[:1500])
print()
print("=== End of Raw Answer ===")
print()

# Try parsing
try:
    structured = _parse_structured_response(result.answer, result.citations)
    print("=== Parsing SUCCEEDED ===")
    print(f"Risk Level: {structured.risk_level}")
    print(f"Reasoning: {structured.reasoning[:100]}...")
    print(f"Assessment: {structured.output.assessment[:100]}...")
except Exception as e:
    print("=== Parsing FAILED ===")
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()
