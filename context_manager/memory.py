"""
ContextForge RAG — Conversation Memory

Persists multi-turn conversation history with:
- MongoDB backend (primary)
- In-memory fallback (development / testing)
- Summary compression when history gets too long
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)


class ConversationMemory:
    """
    Manages conversation state across multiple turns.

    Stores full message history in the database and provides a
    formatted context string for the LLM prompt.
    """

    def __init__(self, max_turns: int = 20) -> None:
        self.max_turns = max_turns

    async def add_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """Persist a single conversation turn."""
        from backend.database import get_db
        db = await get_db()

        now = datetime.utcnow().isoformat()
        await db.add_message(session_id, {
            "role": "user",
            "content": user_message,
            "timestamp": now,
        })
        await db.add_message(session_id, {
            "role": "assistant",
            "content": assistant_message,
            "timestamp": now,
        })

        # Increment turn count
        session = await db.get_session(session_id)
        if session:
            await db.update_session(session_id, {"turn_count": session.get("turn_count", 0) + 1})

    async def get_history_string(
        self,
        session_id: str,
        max_turns: Optional[int] = None,
    ) -> str:
        """
        Return conversation history as a formatted string for the prompt.

        Fetches the last `max_turns` turns (each turn = user + assistant).
        """
        from backend.database import get_db
        db = await get_db()

        limit = (max_turns or self.max_turns) * 2  # ×2 because user+assistant per turn
        messages = await db.get_messages(session_id, limit=limit)

        if not messages:
            return ""

        lines: list[str] = []
        for msg in messages:
            role = msg.get("role", "unknown").capitalize()
            content = msg.get("content", "")
            lines.append(f"{role}: {content}")

        return "\n".join(lines)

    async def ensure_session(self, session_id: str) -> dict[str, Any]:
        """Create a session if it doesn't exist, or return the existing one."""
        from backend.database import get_db
        db = await get_db()

        session = await db.get_session(session_id)
        if session is None:
            session = await db.create_session(session_id)
            logger.info("Created new session: %s", session_id)
        return session

    async def get_session_info(self, session_id: str) -> Optional[dict[str, Any]]:
        """Return session metadata."""
        from backend.database import get_db
        db = await get_db()
        return await db.get_session(session_id)


# ── Global singleton ──────────────────────────────────────────────────────────

_memory: ConversationMemory | None = None


def get_memory() -> ConversationMemory:
    global _memory
    if _memory is None:
        from backend.config import get_settings
        s = get_settings()
        _memory = ConversationMemory(max_turns=s.max_conversation_turns)
    return _memory
