"""Gradio UI for Clinical Decision Support Agent.

Two-tab interface:
1. Assessment: Patient risk assessment with NG12 guidelines
2. Chat: Conversational querying of guidelines
"""

import json
import uuid

import gradio as gr
import httpx

from src.config import get_settings

settings = get_settings()
API_BASE_URL = f"http://{settings.api_host}:{settings.api_port}"

# Session storage for chat
_chat_session_id = None


def get_patient_list():
    """Fetch list of patients from API.

    Returns:
        List of patient IDs
    """
    try:
        response = httpx.get(f"{API_BASE_URL}/assess/patients", timeout=10.0)
        response.raise_for_status()
        data = response.json()
        return [p["patient_id"] for p in data.get("patients", [])]
    except Exception as e:
        print(f"Error fetching patients: {e}")
        # Fallback to known patients if API fails
        return ["PT-101", "PT-102", "PT-103", "PT-104", "PT-105", "PT-106", "PT-107", "PT-108", "PT-109", "PT-110"]


def assess_patient(patient_id):
    """Call API to assess patient risk.

    Args:
        patient_id: Patient identifier

    Returns:
        Tuple of (risk_level, reasoning, output_json)
    """
    if not patient_id:
        return "Select a patient", "", ""

    try:
        response = httpx.post(
            f"{API_BASE_URL}/assess/{patient_id}",
            timeout=60.0,
        )
        response.raise_for_status()
        data = response.json()

        risk_level = data.get("risk_level", "UNKNOWN")
        reasoning = data.get("reasoning", "No reasoning provided")
        confidence = data.get("confidence", 0.0)

        # Build Output JSON block
        output_data = data.get("output", {})
        # Handle both 'citation' (new) and 'citations' (legacy) field names
        citation_list = output_data.get("citation", output_data.get("citations", []))
        output_json = {
            "assessment": output_data.get("assessment", "No assessment provided"),
            "citation": [
                {
                    "source": cit.get("source", "NG12"),
                    "page": cit.get("page", 0),
                    "excerpt": cit.get("excerpt", "")[:200]
                }
                for cit in citation_list
            ]
        }

        # Format risk level with emoji - 4 levels
        risk_emoji = {
            "Urgent Referral": "🔴 URGENT REFERRAL",
            "Urgent Investigation": "🟠 URGENT INVESTIGATION",
            "Routine": "🟢 ROUTINE",
            "Insufficient Info": "⚪ INSUFFICIENT INFO",
            "URGENT_REFERRAL": "🔴 URGENT REFERRAL",
            "URGENT_INVESTIGATION": "🟠 URGENT INVESTIGATION",
            "ROUTINE": "🟢 ROUTINE",
            "INSUFFICIENT_INFO": "⚪ INSUFFICIENT INFO",
        }.get(risk_level, risk_level)

        # Format reasoning with heading and confidence
        full_reasoning = "## Reasoning\n\n"
        full_reasoning += f"**Confidence:** {confidence:.0%}\n\n"
        full_reasoning += f"{reasoning}"

        # Format Output as JSON code block
        output_formatted = f"```json\n{json.dumps(output_json, indent=2)}\n```"

        return risk_emoji, full_reasoning, output_formatted

    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            return "❌ Patient Not Found", f"Patient {patient_id} not found in database.", ""
        return "❌ API Error", f"Error: {e.response.text}", ""
    except Exception as e:
        return "❌ Error", f"Failed to assess patient: {str(e)}", ""


def init_chat_session():
    """Initialize a new chat session.

    Returns:
        Session ID
    """
    global _chat_session_id
    _chat_session_id = str(uuid.uuid4())[:8]
    return _chat_session_id


def chat_send(message, history):
    """Send chat message to API.

    Args:
        message: User message
        history: Current chat history

    Returns:
        Tuple of (updated_history, citations, "")
    """
    global _chat_session_id

    # Handle None history (e.g., when quick-ask buttons are clicked first)
    if history is None:
        history = []

    if not message.strip():
        return history, "", ""

    # Initialize session if needed
    if _chat_session_id is None:
        init_chat_session()

    try:
        print(f"DEBUG: Sending message to API: {message[:50]}...")
        response = httpx.post(
            f"{API_BASE_URL}/chat",
            json={"session_id": _chat_session_id, "message": message},
            timeout=60.0,
        )
        response.raise_for_status()
        data = response.json()
        print(f"DEBUG: API response: {data.get('answer', 'No answer')[:50]}...")

        response_text = data.get("answer", "No response")
        citations = data.get("citations", [])

        # Format citations
        if citations:
            citations_md = "**Sources:**\n\n"
            for cit in citations:
                source = cit.get("source", "NG12")
                page = cit.get("page", "")
                excerpt = cit.get("excerpt", "")[:150]
                citations_md += f"• **{source}** (p.{page}): {excerpt}...\n\n"
        else:
            citations_md = ""

        # Update history - Gradio 5.x uses tuples format: [["user", "message"], ["assistant", "response"]]
        history = history + [[message, response_text]]

        return history, citations_md, ""

    except Exception as e:
        error_msg = f"Error: {str(e)}"
        history = history + [[message, error_msg]]
        return history, "", ""


def clear_chat():
    """Clear chat session.

    Returns:
        Tuple of (empty_history, "", "")
    """
    global _chat_session_id

    if _chat_session_id:
        try:
            httpx.delete(f"{API_BASE_URL}/chat/{_chat_session_id}", timeout=10.0)
        except Exception:
            pass

    _chat_session_id = None
    return [], "", ""


def create_ui():
    """Create Gradio UI with two tabs.

    Returns:
        Gradio Blocks interface
    """
    with gr.Blocks(
        title="Clinical Decision Support Agent",
        css="""
        .risk-urgent { color: #d32f2f; font-weight: bold; font-size: 1.2em; }
        .risk-investigation { color: #f57c00; font-weight: bold; font-size: 1.2em; }
        .risk-routine { color: #388e3c; font-weight: bold; font-size: 1.2em; }
        .risk-unknown { color: #757575; font-weight: bold; font-size: 1.2em; }
        """,
    ) as demo:
        gr.Markdown("# 🏥 Clinical Decision Support Agent")
        gr.Markdown("NG12 Cancer Risk Assessment using AI-powered guideline retrieval")

        with gr.Tabs():
            # ===== Assessment Tab =====
            with gr.TabItem("🩺 Risk Assessment"):
                gr.Markdown("### Assess patient against NG12 guidelines")

                with gr.Row():
                    with gr.Column(scale=1):
                        patient_dropdown = gr.Dropdown(
                            choices=get_patient_list(),
                            label="Select Patient",
                            value="PT-101",
                        )
                        assess_btn = gr.Button("Assess Patient", variant="primary")

                    with gr.Column(scale=2):
                        risk_output = gr.Textbox(
                            label="Risk Level",
                            value="Select a patient and click Assess",
                            interactive=False,
                        )
                        reasoning_output = gr.Markdown(
                            label="Clinical Reasoning",
                            value="*Assessment details will appear here*",
                        )

                output_json = gr.Markdown(
                    label="Output (JSON)",
                    value="*Assessment output will appear here*",
                )

                assess_btn.click(
                    fn=assess_patient,
                    inputs=[patient_dropdown],
                    outputs=[risk_output, reasoning_output, output_json],
                )

            # ===== Chat Tab =====
            with gr.TabItem("💬 Guideline Chat"):
                gr.Markdown("### Ask questions about NG12 guidelines")

                # Quick-ask buttons
                gr.Markdown("**Quick Questions:**")
                with gr.Row():
                    btn_lung = gr.Button("🫁 Lung Cancer Criteria", size="sm")
                    btn_blood = gr.Button("🩸 Blood in Urine", size="sm")
                    btn_voice = gr.Button("🗣️ Hoarseness", size="sm")
                    btn_dysphagia = gr.Button("🍽️ Difficulty Swallowing", size="sm")

                session_id_display = gr.Textbox(
                    label="Session ID",
                    value=init_chat_session(),
                    interactive=False,
                )

                chatbot = gr.Chatbot(
                    label="Conversation",
                    height=400,
                )

                with gr.Row():
                    msg_input = gr.Textbox(
                        label="Your Question",
                        placeholder="Ask about NG12 guidelines (e.g., 'What are the criteria for urgent lung cancer referral?')",
                        scale=8,
                    )
                    send_btn = gr.Button("Send", variant="primary", scale=1)

                citations_chat = gr.Markdown(label="Sources")

                with gr.Row():
                    clear_btn = gr.Button("Clear Conversation")
                    new_session_btn = gr.Button("New Session")

                # Chat interactions
                send_btn.click(
                    fn=chat_send,
                    inputs=[msg_input, chatbot],
                    outputs=[chatbot, citations_chat, msg_input],
                )

                msg_input.submit(
                    fn=chat_send,
                    inputs=[msg_input, chatbot],
                    outputs=[chatbot, citations_chat, msg_input],
                )

                clear_btn.click(
                    fn=clear_chat,
                    inputs=[],
                    outputs=[chatbot, citations_chat, msg_input],
                )

                new_session_btn.click(
                    fn=lambda: (clear_chat()[0], clear_chat()[1], init_chat_session()),
                    inputs=[],
                    outputs=[chatbot, citations_chat, session_id_display],
                )

                # Quick-ask button handlers - pre-defined questions
                LUNG_QUESTION = "What are the referral criteria for suspected lung cancer? When should a patient get a chest X-ray versus urgent referral?"
                BLOOD_QUESTION = "When should visible haematuria trigger an urgent suspected cancer pathway referral?"
                VOICE_QUESTION = "At what age does persistent unexplained hoarseness require urgent referral for laryngeal cancer?"
                DYSPHAGIA_QUESTION = "When should dysphagia prompt an urgent suspected cancer pathway referral for oesophageal cancer?"

                btn_lung.click(
                    fn=lambda history: chat_send(LUNG_QUESTION, history),
                    inputs=[chatbot],
                    outputs=[chatbot, citations_chat, msg_input],
                )

                btn_blood.click(
                    fn=lambda history: chat_send(BLOOD_QUESTION, history),
                    inputs=[chatbot],
                    outputs=[chatbot, citations_chat, msg_input],
                )

                btn_voice.click(
                    fn=lambda history: chat_send(VOICE_QUESTION, history),
                    inputs=[chatbot],
                    outputs=[chatbot, citations_chat, msg_input],
                )

                btn_dysphagia.click(
                    fn=lambda history: chat_send(DYSPHAGIA_QUESTION, history),
                    inputs=[chatbot],
                    outputs=[chatbot, citations_chat, msg_input],
                )

        gr.Markdown("---")
        gr.Markdown(
            "💡 **Note:** This is a clinical decision support tool. "
            "Always verify recommendations against the official NG12 guidelines."
        )

    return demo


def main():
    """Launch Gradio UI."""
    demo = create_ui()
    demo.launch(
        server_name="0.0.0.0",
        server_port=settings.gradio_port,
        show_error=True,
        share=True,
    )


if __name__ == "__main__":
    main()
