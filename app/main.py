"""
app/main.py
------------
FastAPI application entry point.

Routes:
  GET  /              → Serves the chat UI (index.html)
  POST /session/new   → Creates a new counselling session, returns opening message
  POST /chat          → Handles a student message, returns bot reply
  GET  /session/{id}/scores → Returns accumulated interest scores for a session

Run:
  uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
"""

import os
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv

from app.llm import get_opening_message, get_next_response
from app.session import (
    create_session,
    get_session,
    update_session_after_student_reply,
    update_session_after_bot_reply,
    mark_recommendation_given,
    get_top_streams,
)
from classifier.predictor import predictor

# ---------------------------------------------------------------------------
# Load environment variables from .env file
# ---------------------------------------------------------------------------
load_dotenv()

# ---------------------------------------------------------------------------
# FastAPI app initialization
# ---------------------------------------------------------------------------
app = FastAPI(
    title="AI Career Counsellor",
    description="Intelligent adaptive career counsellor chatbot for university admissions.",
    version="1.0.0",
)

# Allow frontend to call API (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (CSS, JS)
app.mount("/static", StaticFiles(directory="static"), name="static")


# ---------------------------------------------------------------------------
# Request/Response schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    session_id: str
    message: str


class ChatResponse(BaseModel):
    session_id: str
    bot_reply: str
    classifier_result: dict    # Raw classifier output for this turn
    top_streams: list          # Accumulated top 3 streams so far
    turn_count: int
    recommendation_given: bool


class NewSessionResponse(BaseModel):
    session_id: str
    opening_message: str


# ---------------------------------------------------------------------------
# Startup: load classifier once so first request is fast
# ---------------------------------------------------------------------------
@app.on_event("startup")
async def startup_event():
    """Pre-load the classifier on startup."""
    try:
        predictor.load()
        print("[App] Classifier loaded on startup.")
    except FileNotFoundError as e:
        print(f"[App Warning] {e}")
        print("[App Warning] Classifier not found. Train it first with:")
        print("  python classifier/train_classifier.py")


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    """Serve the chat frontend."""
    html_path = os.path.join("templates", "index.html")
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="UI template not found.")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.post("/session/new", response_model=NewSessionResponse)
async def new_session():
    """
    Start a new counselling session.
    Returns a session_id and the bot's opening greeting + first question.
    """
    # Check Gemini API key
    if not os.getenv("GEMINI_API_KEY"):
        raise HTTPException(
            status_code=500,
            detail="GEMINI_API_KEY not set. Add it to your .env file."
        )

    session_id = create_session()
    opening_message = get_opening_message()

    # Store the bot's opening in session history
    update_session_after_bot_reply(session_id, opening_message)

    return NewSessionResponse(
        session_id=session_id,
        opening_message=opening_message,
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Process a student's message and return the bot's next response.

    Flow per turn:
      1. Validate session
      2. Run classifier on student's message
      3. Accumulate scores into session
      4. Send enriched history to Gemini
      5. Store bot reply in session
      6. Return reply + metadata to frontend
    """
    session = get_session(request.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found. Start a new session.")

    if session.recommendation_given:
        raise HTTPException(
            status_code=400,
            detail="Recommendation already given. Please start a new session."
        )

    # Step 1: Run classifier on student response
    try:
        clf_result = predictor.predict(request.message)
    except FileNotFoundError:
        # Graceful degradation — if classifier not trained, proceed without hint
        clf_result = {"stream": "Unknown", "confidence": 0.0, "all_scores": {}}

    classifier_hint = clf_result["stream"] if clf_result["confidence"] > 0.4 else None

    # Step 2: Update session with student message + scores
    update_session_after_student_reply(request.session_id, request.message, clf_result)

    # Step 3: Get Gemini's next response
    bot_reply = get_next_response(
        conversation_history=session.history,
        classifier_hint=classifier_hint,
    )

    # Step 4: Store bot reply in session history
    update_session_after_bot_reply(request.session_id, bot_reply)

    # Step 5: Check if recommendation was given
    if "RECOMMENDATION:" in bot_reply:
        mark_recommendation_given(request.session_id)

    # Step 6: Build response
    top_streams = get_top_streams(request.session_id, top_n=3)

    return ChatResponse(
        session_id=request.session_id,
        bot_reply=bot_reply,
        classifier_result=clf_result,
        top_streams=top_streams,
        turn_count=session.turn_count,
        recommendation_given=session.recommendation_given,
    )


@app.get("/session/{session_id}/scores")
async def get_scores(session_id: str):
    """
    Return accumulated interest scores for a session.
    Useful for debugging and presentation demos.
    """
    session = get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    top = get_top_streams(session_id, top_n=8)
    return {
        "session_id": session_id,
        "turn_count": session.turn_count,
        "accumulated_scores": dict(top),
        "recommendation_given": session.recommendation_given,
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "classifier_loaded": predictor._loaded,
        "gemini_key_set": bool(os.getenv("GEMINI_API_KEY")),
    }
