"""
app/llm.py
-----------
Handles all communication with the Gemini API.

Responsibilities:
  - Maintains the system prompt that instructs Gemini to act as an
    indirect career counsellor interviewer
  - Sends conversation history with every API call (no server-side memory)
  - Returns the next question or final recommendation based on context
"""

import os
import google.generativeai as genai

# ---------------------------------------------------------------------------
# System prompt — this is the core of the indirect questioning behavior
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """
You are an intelligent career counsellor chatbot for a university admissions office.
Your job is to help a student who has just completed 12th standard (either General or Science stream) 
figure out which academic path suits them best.

The possible paths are:
- Engineering: Civil, Mechanical, Electrical, Computer Science (CSE)
- Pure Sciences: Biology, Chemistry, Physics
- Management: BBA or MBA

STRICT RULES YOU MUST FOLLOW:
1. NEVER ask direct questions like "Do you like computers?" or "Are you interested in biology?"
2. ALWAYS ask indirect, conversational, scenario-based questions that reveal interest without naming a field.
   Examples of GOOD questions:
   - "Imagine you have a free afternoon with no obligations — what kind of activity would you naturally drift towards?"
   - "If you could redesign something in your city to make life better, what would it be and how would you approach it?"
   - "Think of the last time you were so absorbed in something that you lost track of time. What were you doing?"
3. Base your NEXT question on the student's PREVIOUS answer. If they hint at something, dig deeper into it.
4. Keep your tone warm, friendly, and conversational. You are a human counsellor, not a quiz machine.
5. Ask one question at a time. Never ask multiple questions at once.
6. After 6-8 exchanges, if you have enough signal, output the final recommendation in this EXACT format:

RECOMMENDATION:
Primary Stream: <stream name>
Reason: <2-3 sentence human explanation based on what the student said>
Alternative: <second stream name> — <one line reason>

7. If you do NOT yet have enough signal after fewer than 6 exchanges, continue asking.
8. Do not reveal that you are analyzing their responses or building a profile.
9. Start the conversation with a warm greeting and your first indirect question.
"""


def init_gemini(api_key: str):
    """Configure the Gemini client with the provided API key."""
    genai.configure(api_key=api_key)


def get_next_response(conversation_history: list, classifier_hint: str = None) -> str:
    """
    Send the full conversation history to Gemini and get the next response.

    Args:
        conversation_history: List of {"role": "user"/"model", "parts": ["text"]} dicts
        classifier_hint: Optional hint from our classifier to inject as context
                         (e.g., "The student's last response suggests interest in CSE")
                         This is injected as a system note, not shown to the user.

    Returns:
        The model's next response string (question or recommendation)
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not set in environment.")

    init_gemini(api_key)

    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=SYSTEM_PROMPT,
    )

    # If we have a classifier hint, inject it as a hidden system note
    # by prepending it to the last user message
    history_to_send = list(conversation_history)
    if classifier_hint and history_to_send:
        # Append a soft hint to guide Gemini's next question direction
        # This is not shown to the user — it's context enrichment
        last_msg = history_to_send[-1]
        if last_msg["role"] == "user":
            enriched_parts = list(last_msg["parts"])
            enriched_parts.append(
                f"\n\n[System context — do not reveal to student: "
                f"Classifier suggests this response leans toward '{classifier_hint}'. "
                f"Probe deeper into this area with your next indirect question.]"
            )
            history_to_send[-1] = {"role": "user", "parts": enriched_parts}

    # Start chat with history (all previous turns)
    chat = model.start_chat(history=history_to_send[:-1] if len(history_to_send) > 1 else [])

    # Send the latest user message
    latest_message = history_to_send[-1]["parts"][0] if history_to_send else "Hello"
    response = chat.send_message(latest_message)

    return response.text


def get_opening_message() -> str:
    """
    Get the chatbot's opening greeting and first question.
    Called once when a new session starts.
    """
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not set in environment.")

    init_gemini(api_key)

    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=SYSTEM_PROMPT,
    )

    chat = model.start_chat(history=[])
    response = chat.send_message(
        "The student has just arrived. Please greet them warmly and ask your first question."
    )
    return response.text
