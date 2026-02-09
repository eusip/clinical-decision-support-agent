# Chat Prompts Documentation

This document describes the prompt engineering strategy for the clinical decision support agent's conversational query feature.

## Overview

The chat endpoint provides a conversational interface for querying NG12 guidelines, allowing clinicians to ask follow-up questions and explore guideline details interactively.

## System Prompt

**Location:** `src/api/routers/chat.py:CHAT_SYSTEM_PROMPT`

### Purpose

Guide the LLM to provide helpful, evidence-based answers to guideline questions while maintaining conversational context and proper citation format.

### Key Design Decisions

1. **Strict Context Adherence**: Answer ONLY from provided context
   - Prevents hallucination of non-existent guidelines
   - Falls back to explicit "couldn't find information" message

2. **Citation Format**: Standardized inline citations
   - Format: `[NG12, Section Heading, p.X]`
   - Section heading provides navigational context
   - Page number enables quick reference

3. **Conciseness**: Brief but thorough responses
   - Clinical workflows demand efficiency
   - Avoids information overload while ensuring completeness

4. **Conversation Memory**: Maintains last 5 messages
   - Enables follow-up questions
   - Provides context for ambiguous queries
   - Truncates to manage token usage

## Prompt Template

```python
CHAT_SYSTEM_PROMPT = """You are a helpful clinical guidelines assistant specializing in NICE NG12 cancer recognition and referral guidelines.

Answer ONLY from the provided context (retrieved NG12 guideline sections).

If the context does not contain sufficient information to answer the question, say: "I couldn't find specific information about this in the NG12 guidelines."

Always include citations in the format [NG12, [Section Heading], p.X] where Section Heading is the specific section (e.g., 'Recommendations by Site', 'Recommendations by Symptom') and X is the page number.

Be concise but thorough. You can handle follow-up questions using the conversation history."""
```

## Query Flow

### 1. Session Management

```python
# Get or create session
if request.session_id not in sessions:
    sessions[request.session_id] = ChatSession(session_id=request.session_id)

session = sessions[request.session_id]
session.add_message(role="user", content=request.message)
```

### 2. Context Building

```python
# Build conversation context (last 5 messages)
history = session.get_history(limit=5)
conversation_context = []
for msg in history[:-1]:  # Exclude current message
    conversation_context.append({"role": msg.role, "content": msg.content})
```

### 3. RAG Retrieval

```python
result = pipeline.query(
    query=request.message,
    system_prompt=CHAT_SYSTEM_PROMPT,
    top_k=5,
    temperature=0.1,
)
```

### 4. Response Storage

```python
session.add_message(
    role="assistant",
    content=result.answer,
    citations=result.citations,
)
```

## Temperature Setting

- **Value**: 0.1 (low temperature)
- **Rationale**: Consistent, factual responses are prioritized over creative or varied explanations. Clinical queries demand reliability.

## Top-k Retrieval

- **Value**: 5 chunks
- **Rationale**: Provides sufficient context for complex questions that may span multiple guideline sections (e.g., "What are the criteria for both lung and breast cancer referrals?").

## Conversation History Strategy

### Limit: 5 Messages

```python
history = session.get_history(limit=5)
```

**Rationale:**
- Balances context awareness with token efficiency
- NG12 guideline queries typically don't require deep conversation trees
- Prevents context window overflow with Gemini models

### Format

Messages are formatted as role-content pairs:

```python
[
    {"role": "user", "content": "What are the lung cancer referral criteria?"},
    {"role": "assistant", "content": "According to NG12... [NG12, Lung cancer, p.9]"},
    {"role": "user", "content": "What about for someone under 40?"}  # Follow-up
]
```

## Citation Format

### Inline Citations

The LLM generates citations in this format:

```
According to NG12 guidelines, patients aged 40 and over with unexplained
haemoptysis should be referred using a suspected cancer pathway [NG12,
Recommendations by Site, p.9].
```

### Structured Citations

API responses include structured citation data:

```json
{
  "citations": [
    {
      "source": "NG12",
      "page": 9,
      "excerpt": "Refer people using a suspected cancer pathway referral for lung cancer if they: are aged 40 and over with unexplained haemoptysis."
    }
  ]
}
```

## Response Formatting

### Chat UI Display

The Gradio UI displays:

1. **Assistant Response**: Formatted as markdown
2. **Sources Section**: Bulleted list of citations with excerpts

```python
if citations:
    citations_md = "**Sources:**\n\n"
    for cit in citations:
        citations_md += f"• **{source}** (p.{page}): {excerpt}...\n\n"
```

## Fallback Behavior

When the context doesn't contain relevant information:

```
I couldn't find specific information about this in the NG12 guidelines.
```

This explicit fallback:
- Prevents hallucination
- Signals to users that they may need to consult other sources
- Maintains trust in the system

## Example Conversations

### Example 1: Direct Question

**User:** What are the referral criteria for suspected lung cancer?

**Assistant:** According to NG12 guidelines, refer people using a suspected cancer pathway for lung cancer if they:
- Are aged 40 and over with unexplained haemoptysis [NG12, Lung cancer, p.9]
- Have a chest X-ray suggestive of lung cancer [NG12, Lung cancer, p.9]

Consider an urgent chest X-ray within 2 weeks for people aged 40 and over with persistent chest infection [NG12, Recommendations by Site, p.10].

### Example 2: Follow-up Question

**User:** What are the referral criteria for suspected lung cancer?

**Assistant:** [Responds with lung cancer criteria]

**User:** What about breast cancer?

**Assistant:** For breast cancer, NG12 recommends urgent suspected cancer pathway referral if:
- Aged 30 and over with an unexplained breast lump [NG12, Breast cancer, p.16]
- Aged 50 and over with any of: nipple discharge, skin changes, or axillary lump [NG12, Breast cancer, p.16]

### Example 3: Unavailable Information

**User:** What are the chemotherapy protocols for stage 3 lung cancer?

**Assistant:** I couldn't find specific information about this in the NG12 guidelines.

## Quick-Ask Buttons

The Gradio UI provides quick-ask buttons with pre-defined questions:

| Button | Question |
|--------|----------|
| Lung Cancer Criteria | "What are the referral criteria for suspected lung cancer? When should a patient get a chest X-ray versus urgent referral?" |
| Breast Lump | "What are the NG12 guidelines for urgent referral of breast lumps? What age thresholds apply?" |
| Blood in Urine | "When should visible haematuria trigger an urgent suspected cancer pathway referral?" |
| Hoarseness | "At what age does persistent unexplained hoarseness require urgent referral for laryngeal cancer?" |
| Difficulty Swallowing | "When should dysphagia prompt an urgent suspected cancer pathway referral for oesophageal cancer?" |

These buttons demonstrate typical use cases and provide one-click access to common queries.

## Session Management

### In-Memory Storage

```python
sessions: Dict[str, ChatSession] = {}
```

Sessions are stored in memory (as per requirements). Each session:
- Has a unique UUID (first 8 characters displayed in UI)
- Maintains message history
- Can be cleared or deleted

### Session Lifecycle

1. **Creation**: New session on first message or "New Session" button
2. **Activity**: Messages added to history
3. **Clear**: History emptied, session ID retained
4. **Delete**: Session removed from memory (on "New Session" or cleanup)

## Error Handling

If the RAG pipeline fails:

```python
error_msg = f"Error: {str(e)}"
history = history + [
    {"role": "user", "content": message},
    {"role": "assistant", "content": error_msg}
]
```

The error is displayed to the user in the chat interface.

## Comparison with Assessment Prompts

| Aspect | Assessment | Chat |
|--------|------------|------|
| **Output format** | Structured JSON | Natural language |
| **Risk levels** | 4 categories | N/A |
| **Citations** | Structured list | Inline + structured |
| **Temperature** | 0.1 | 0.1 |
| **History** | None | Last 5 messages |
| **System role** | Decision support | Guidelines assistant |
| **Fallback** | Risk level default | "Couldn't find information" |

## Version History

| Version | Date | Changes |
|---------|------|---------|
| 1.0 | 2025-01 | Initial prompt with conversation support |
