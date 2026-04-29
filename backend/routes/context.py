"""
ContextForge RAG — Context Inspection Route
GET /context/{session_id} — Inspect conversation context
"""

from __future__ import annotations

import logging
from fastapi import APIRouter, HTTPException

from backend.database import get_db
from context_manager.memory import get_memory
from context_manager.token_budget import get_token_budget_manager

router = APIRouter(prefix="/context", tags=["context"])
logger = logging.getLogger(__name__)


@router.get("/{session_id}", summary="Inspect conversation context for a session")
async def get_context(session_id: str):
    """
    Return the current conversation context for a session.

    Includes:
    - Session metadata (turn count, created_at)
    - Full message history
    - Token usage breakdown
    """
    db = await get_db()
    session = await db.get_session(session_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail=f"Session '{session_id}' not found.",
        )

    # Get messages
    messages = await db.get_messages(session_id, limit=100)

    # Token analysis
    memory = get_memory()
    history_text = await memory.get_history_string(session_id)
    budget = get_token_budget_manager()
    history_tokens = budget.count(history_text)

    return {
        "session_id": session_id,
        "turn_count": session.get("turn_count", 0),
        "created_at": session.get("created_at"),
        "last_updated": session.get("last_updated"),
        "messages": messages,
        "token_analysis": {
            "conversation_history_tokens": history_tokens,
            "history_budget": budget.user_budget,
            "budget_used_pct": round(history_tokens / max(1, budget.user_budget), 3),
        },
    }


@router.delete("/{session_id}", summary="Clear a conversation session")
async def clear_context(session_id: str):
    """Delete all messages and reset the session (does NOT remove documents)."""
    db = await get_db()
    session = await db.get_session(session_id)

    if session is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")

    # Reset messages (implementation differs between stores)
    if hasattr(db, "_messages"):
        # InMemoryStore
        db._messages[session_id] = []
        await db.update_session(session_id, {"turn_count": 0})
    else:
        # MongoDB: delete messages collection entries
        await db._db.messages.delete_many({"session_id": session_id})
        await db.update_session(session_id, {"turn_count": 0})

    return {"status": "cleared", "session_id": session_id}
