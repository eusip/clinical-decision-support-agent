"""Chat router for conversational endpoints."""

from typing import Dict

from fastapi import APIRouter, HTTPException

from src.config import get_settings
from src.data.models import ChatRequest, ChatResponse, ChatSession, Citation
from src.llm.gemini_client import GeminiClient
from src.rag.pipeline import RAGPipeline
from src.rag.vector_store import VectorStore

router = APIRouter(prefix="/chat", tags=["chat"])

# In-memory session store (as per requirements)
sessions: Dict[str, ChatSession] = {}

# System prompt for chat
CHAT_SYSTEM_PROMPT = """You are a helpful clinical guidelines assistant specializing in NICE NG12 cancer recognition and referral guidelines.

Answer ONLY from the provided context (retrieved NG12 guideline sections).

If the context does not contain sufficient information to answer the question, say: "I couldn't find specific information about this in the NG12 guidelines."

Always include citations in the format [NG12, [Section Heading], p.X] where Section Heading is the specific section (e.g., 'Recommendations by Site', 'Recommendations by Symptom') and X is the page number.

Be concise but thorough. You can handle follow-up questions using the conversation history."""


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Send a message to the chat interface.

    Args:
        request: Chat request with session_id and message

    Returns:
        Chat response with assistant's reply
    """
    settings = get_settings()

    # 1. Get or create session
    if request.session_id not in sessions:
        sessions[request.session_id] = ChatSession(session_id=request.session_id)

    session = sessions[request.session_id]

    # 2. Add user message to history
    session.add_message(role="user", content=request.message)

    # 3. Initialize RAG pipeline
    store = VectorStore(settings.chroma_path, settings.chroma_collection_name)
    client = GeminiClient(settings.openrouter_api_key)
    pipeline = RAGPipeline(store, client)

    # 4. Build conversation context for retrieval (last 5 messages excluding current)
    history = session.get_history(limit=5)
    conversation_context = []
    for msg in history[:-1]:  # Exclude current message (already added)
        conversation_context.append({"role": msg.role, "content": msg.content})

    # 5. Build enriched query with conversation context for better retrieval
    if conversation_context:
        # Include previous conversation to improve retrieval for follow-up questions
        context_parts = []
        for msg in conversation_context[-3:]:  # Last 3 messages for context
            context_parts.append(f"{msg['role']}: {msg['content']}")
        enriched_query = f"Conversation history:\n" + "\n".join(context_parts) + f"\n\nCurrent question: {request.message}"
    else:
        enriched_query = request.message

    # 6. Retrieve relevant chunks with conversation context
    result = pipeline.query(
        query=enriched_query,
        system_prompt=CHAT_SYSTEM_PROMPT,
        top_k=request.top_k,
        temperature=0.1,
        conversation_messages=conversation_context,
    )

    # 7. Add assistant response to history
    session.add_message(
        role="assistant",
        content=result.answer,
        citations=result.citations,
    )

    # 7. Return response
    return ChatResponse(
        session_id=request.session_id,
        answer=result.answer,
        citations=result.citations,
    )


@router.get("/{session_id}/history")
async def get_history(session_id: str) -> list:
    """Get conversation history for a session.

    Args:
        session_id: Session identifier

    Returns:
        List of messages
    """
    if session_id not in sessions:
        return []

    session = sessions[session_id]
    return [
        {
            "role": msg.role,
            "content": msg.content,
            "citations": [
                {"page": c.page, "excerpt": c.excerpt}
                for c in (msg.citations or [])
            ],
            "timestamp": msg.timestamp.isoformat(),
        }
        for msg in session.messages
    ]


@router.delete("/{session_id}")
async def clear_session(session_id: str) -> dict:
    """Clear a chat session.

    Args:
        session_id: Session identifier

    Returns:
        Success message
    """
    if session_id in sessions:
        del sessions[session_id]

    return {"status": "deleted"}
