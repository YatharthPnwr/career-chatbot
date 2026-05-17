"""
app/session.py
---------------
Manages per-user session state for the career counsellor chatbot.

Since FastAPI is stateless, we store session data in an in-memory dictionary.
Each session tracks:
  - Conversation history (for Gemini context)
  - Accumulated interest scores from the classifier (per stream)
  - Turn count
  - Whether a recommendation has been made

NOTE: For production, replace the in-memory dict with Redis or a database.
For this lab project, in-memory is sufficient.
"""

import uuid
from typing import Dict, Optional
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# All possible stream names (must match label_map.json)
# ---------------------------------------------------------------------------
ALL_STREAMS = [
    "Civil Engineering",
    "Mechanical Engineering",
    "Electrical Engineering",
    "Computer Science Engineering",
    "Biology",
    "Chemistry",
    "Physics",
    "Management (BBA/MBA)",
]


@dataclass
class Session:
    """Represents a single student counselling session."""

    session_id: str
    # Gemini conversation history — list of {"role": ..., "parts": [...]}
    history: list = field(default_factory=list)
    # Accumulated classifier scores per stream across all turns
    accumulated_scores: Dict[str, float] = field(
        default_factory=lambda: {stream: 0.0 for stream in ALL_STREAMS}
    )
    turn_count: int = 0
    recommendation_given: bool = False


# ---------------------------------------------------------------------------
# In-memory session store
# ---------------------------------------------------------------------------
_sessions: Dict[str, Session] = {}


def create_session() -> str:
    """Create a new session and return its ID."""
    session_id = str(uuid.uuid4())
    _sessions[session_id] = Session(session_id=session_id)
    return session_id


def get_session(session_id: str) -> Optional[Session]:
    """Retrieve an existing session by ID."""
    return _sessions.get(session_id)


def update_session_after_student_reply(session_id: str, student_text: str, classifier_result: dict):
    """
    After a student submits a message:
    1. Add their message to conversation history
    2. Accumulate classifier scores into session

    Args:
        session_id: Session identifier
        student_text: The student's raw reply text
        classifier_result: Output from InterestPredictor.predict()
    """
    session = _sessions[session_id]

    # Add student message to Gemini history
    session.history.append({"role": "user", "parts": [student_text]})
    session.turn_count += 1

    # Accumulate classifier scores (running sum, not replace)
    for stream, score in classifier_result["all_scores"].items():
        if stream in session.accumulated_scores:
            session.accumulated_scores[stream] += score


def update_session_after_bot_reply(session_id: str, bot_text: str):
    """
    After the bot generates a response:
    Add it to the conversation history.
    """
    session = _sessions[session_id]
    session.history.append({"role": "model", "parts": [bot_text]})


def mark_recommendation_given(session_id: str):
    """Mark that a final recommendation has been delivered for this session."""
    _sessions[session_id].recommendation_given = True


def get_top_streams(session_id: str, top_n: int = 3) -> list:
    """Return top N streams by accumulated score for a session."""
    session = _sessions[session_id]
    sorted_streams = sorted(
        session.accumulated_scores.items(), key=lambda x: x[1], reverse=True
    )
    return sorted_streams[:top_n]


def delete_session(session_id: str):
    """Remove a session from memory (optional cleanup)."""
    _sessions.pop(session_id, None)
