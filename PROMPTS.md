# Assessment Prompts Documentation

This document describes the prompt engineering strategy for the clinical decision support agent's patient assessment feature.

## Overview

The assessment endpoint evaluates patient data against NICE NG12 cancer recognition and referral guidelines to determine the appropriate care pathway.

## System Prompt

**Location:** `src/api/routers/assessment.py:ASSESSMENT_SYSTEM_PROMPT`

### Purpose

Guide the LLM to produce structured JSON output with consistent risk classification, clinical reasoning, and evidence citations from the NG12 guidelines.

### Key Design Decisions

1. **Structured Output Format**: Enforces a JSON schema with three required fields:
   - `output.assessment`: Clear, actionable statement
   - `output.citation`: List of evidence sources with metadata
   - `risk_level`: One of four standardized categories
   - `reasoning`: Clinical logic explanation (citation-free)

2. **Risk Level Taxonomy**: Four mutually exclusive categories
   - `Urgent Referral`: Immediate suspected cancer pathway
   - `Urgent Investigation`: Tests needed before referral (e.g., chest X-ray)
   - `Routine`: Standard care pathway sufficient
   - `Insufficient Info`: Cannot determine from available data

3. **Citation Separation**: Reasoning field must NOT contain citations
   - Prevents mixing of clinical logic and evidence references
   - Enables clean extraction for UI display
   - Allows post-processing to remove citation markers if present

4. **Grounding Strategy**: Answer ONLY from retrieved NG12 chunks
   - RAG pipeline retrieves top-k relevant guideline sections
   - LLM constrained to use provided context
   - Reduces hallucination risk for clinical decisions

## Prompt Template

```python
ASSESSMENT_SYSTEM_PROMPT = """You are a clinical decision support assistant specializing in cancer referral guidelines.

Your task is to evaluate the patient against the NICE NG12 "Suspected cancer: recognition and referral" guidelines.

You must respond with a JSON object matching this exact structure:

{
    "output": {
        "assessment": "Clear statement of what the patient needs...",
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
    "reasoning": "Detailed clinical reasoning..."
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
```

## Query Construction

Patient data is formatted into a natural language query:

```python
query = f"""Patient: {patient.age}-year-old {patient.gender}
Smoking: {patient.smoking_history}
Symptoms ({patient.symptom_duration_days} days): {symptom_list}

What is the appropriate referral pathway according to NG12 guidelines?"""
```

This format mirrors how a clinician might present a case, making it easier for the LLM to apply guideline criteria.

## Response Parsing

The `_parse_structured_response()` function handles edge cases:

1. **JSON Extraction**: Handles markdown code blocks (` ```json...``` `)
2. **Nested JSON Detection**: Some LLM responses contain nested JSON in the assessment field - this is detected and flattened
3. **Field Normalization**: Accepts both `citation` and `citations` keys for backward compatibility
4. **Risk Level Mapping**: Case-insensitive matching with keyword detection
5. **Citation Fallback**: Uses RAG pipeline citations if LLM fails to include them

## Temperature Setting

- **Value**: 0.1 (low temperature)
- **Rationale**: Clinical assessments require consistency and adherence to guideline criteria. Low temperature reduces creative interpretation.

## Top-k Retrieval

- **Value**: 5 chunks
- **Rationale**: Balances comprehensiveness with relevance. NG12 guidelines often have multiple applicable sections for a given symptom combination.

## Citation Format

Rich citations enable precise source verification:

```json
{
  "source": "NG12 > Recommendations by Site > Lung cancer",
  "page": 10,
  "chunk_id": "ng12_0010_0001",
  "excerpt": "Refer people using a suspected cancer pathway referral..."
}
```

- **source**: Hierarchical path through NG12 document structure
- **page**: Physical page number for quick reference
- **chunk_id**: Internal identifier for traceability
- **excerpt**: Direct quote supporting the decision

## Error Handling

If parsing fails, the system falls back to a basic response:

```python
StructuredAssessmentResponse(
    output=AssessmentOutput(
        assessment=result.answer[:200],
        citation=result.citations,
    ),
    risk_level=RiskLevel.URGENT_INVESTIGATION,
    reasoning="Assessment generated. Please review the output for details.",
)
```

This ensures the API always returns a valid response even when the LLM produces malformed output.

## Confidence Scoring

Confidence is calculated based on citation count:

```python
confidence = 0.9 if len(structured_response.output.citation) >= 2 else 0.7
```

- **0.9**: Multiple supporting citations (higher confidence)
- **0.7**: Single or no citations (review recommended)

## Example Output

### PT-101 (Urgent Referral)

```json
{
  "patient_id": "PT-101",
  "risk_level": "Urgent Referral",
  "reasoning": "The patient is 55 years old and presents with unexplained haemoptysis... According to NICE NG12 guidelines, individuals aged 40 and over with unexplained haemoptysis should be referred...",
  "output": {
    "assessment": "Urgent referral for suspected lung cancer due to unexplained haemoptysis in a 55-year-old patient.",
    "citation": [
      {
        "source": "NG12 > Lung cancer > 1.1.1",
        "page": 9,
        "excerpt": "Refer people using a suspected cancer pathway referral for lung cancer if they: are aged 40 and over with unexplained haemoptysis."
      }
    ]
  },
  "confidence": 0.9
}
```

### PT-103 (Urgent Investigation)

```json
{
  "patient_id": "PT-103",
  "risk_level": "Urgent Investigation",
  "reasoning": "The patient is a 45-year-old male with a persistent cough... A persistent cough could be indicative of a persistent chest infection... an urgent chest X-ray is the appropriate next step...",
  "output": {
    "assessment": "Urgent chest X-ray for suspected lung cancer due to persistent cough and shortness of breath in a 45-year-old ex-smoker.",
    "citation": [
      {
        "source": "NG12 > Recommendations by Site > Lung cancer",
        "page": 10,
        "excerpt": "Consider an urgent chest X-ray (to be done within 2 weeks) to assess for lung cancer in people aged 40 and over with any of the following: persistent or recurrent chest infection"
      }
    ]
  },
  "confidence": 0.7
}
```

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2025-01 | Initial prompt with 4 risk levels |
