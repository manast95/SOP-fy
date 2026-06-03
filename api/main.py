"""SOP-fy FastAPI — production-shaped /chat endpoint.

Run:  uvicorn api.main:app --reload --port 8000   (or: make api)
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.rag.chain import AnswerResult, answer
from src.utils.logging import get_logger

logger = get_logger(__name__)

app = FastAPI(
    title="SOP-fy API",
    description="Grounded, cited Q&A over a synthetic AML SOP corpus. Fully local.",
    version="1.0.0",
)

# In-memory per-session history. Swap for Redis/DB in production (see README).
_SESSIONS: dict[str, list[dict[str, str]]] = {}


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["What is the CTR threshold?"])
    session_id: str = Field("default", description="Conversation id for multi-turn memory.")


class Citation(BaseModel):
    source_section: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    refused: bool
    top_score: float
    matched_span: str | None = None


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    """Answer one turn, grounded in the SOP corpus, with conversation memory."""
    from src.rag.prompts import REFUSAL_STRING

    history = _SESSIONS.setdefault(req.session_id, [])
    result: AnswerResult = answer(req.question, history)

    history.extend(
        [
            {"role": "user", "content": req.question},
            {"role": "assistant", "content": result.answer},
        ]
    )

    top_score = max((s for _, s in result.retrieved), default=0.0)
    return ChatResponse(
        answer=result.answer,
        citations=result.citations,
        refused=result.answer.strip() == REFUSAL_STRING,
        top_score=round(top_score, 3),
        matched_span=result.matched_span,
    )


@app.delete("/session/{session_id}")
def clear_session(session_id: str) -> dict[str, str]:
    """Forget a conversation's history."""
    _SESSIONS.pop(session_id, None)
    return {"status": "cleared", "session_id": session_id}
