"""
ContextForge RAG — MongoDB Async Client
Uses Motor for async MongoDB access with graceful in-memory fallback.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Optional
from uuid import uuid4

logger = logging.getLogger(__name__)

# ── Try Motor (MongoDB async driver) ─────────────────────────────────────────
try:
    import motor.motor_asyncio
    MOTOR_AVAILABLE = True
except ImportError:
    MOTOR_AVAILABLE = False
    logger.warning("motor not installed — using in-memory fallback")


class InMemoryStore:
    """Simple in-memory fallback for conversation storage (dev/test mode)."""

    def __init__(self) -> None:
        self._sessions: dict[str, dict[str, Any]] = {}
        self._messages: dict[str, list[dict[str, Any]]] = {}
        self._documents: dict[str, dict[str, Any]] = {}

    # ── Sessions ─────────────────────────────────────────────────────────────
    async def create_session(self, session_id: str) -> dict[str, Any]:
        now = datetime.utcnow().isoformat()
        self._sessions[session_id] = {
            "session_id": session_id,
            "created_at": now,
            "last_updated": now,
            "turn_count": 0,
        }
        self._messages[session_id] = []
        return self._sessions[session_id]

    async def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        return self._sessions.get(session_id)

    async def update_session(self, session_id: str, data: dict[str, Any]) -> None:
        if session_id in self._sessions:
            self._sessions[session_id].update(data)
            self._sessions[session_id]["last_updated"] = datetime.utcnow().isoformat()

    # ── Messages ─────────────────────────────────────────────────────────────
    async def add_message(self, session_id: str, message: dict[str, Any]) -> None:
        if session_id not in self._messages:
            self._messages[session_id] = []
        self._messages[session_id].append(message)

    async def get_messages(
        self, session_id: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        msgs = self._messages.get(session_id, [])
        return msgs[-limit:]

    # ── Documents ─────────────────────────────────────────────────────────────
    async def store_document(self, doc_meta: dict[str, Any]) -> None:
        doc_id = doc_meta.get("document_id", str(uuid4()))
        self._documents[doc_id] = doc_meta

    async def get_document(self, document_id: str) -> Optional[dict[str, Any]]:
        return self._documents.get(document_id)

    async def list_documents(self) -> list[dict[str, Any]]:
        return list(self._documents.values())


class MongoDBStore:
    """Production MongoDB store using Motor async client."""

    def __init__(self, uri: str, db_name: str) -> None:
        self._client = motor.motor_asyncio.AsyncIOMotorClient(uri)
        self._db = self._client[db_name]

    # ── Sessions ─────────────────────────────────────────────────────────────
    async def create_session(self, session_id: str) -> dict[str, Any]:
        now = datetime.utcnow()
        doc = {
            "session_id": session_id,
            "created_at": now,
            "last_updated": now,
            "turn_count": 0,
        }
        await self._db.sessions.insert_one(doc)
        return doc

    async def get_session(self, session_id: str) -> Optional[dict[str, Any]]:
        return await self._db.sessions.find_one(
            {"session_id": session_id}, {"_id": 0}
        )

    async def update_session(self, session_id: str, data: dict[str, Any]) -> None:
        data["last_updated"] = datetime.utcnow()
        await self._db.sessions.update_one(
            {"session_id": session_id}, {"$set": data}
        )

    # ── Messages ─────────────────────────────────────────────────────────────
    async def add_message(self, session_id: str, message: dict[str, Any]) -> None:
        message["session_id"] = session_id
        await self._db.messages.insert_one(message)

    async def get_messages(
        self, session_id: str, limit: int = 50
    ) -> list[dict[str, Any]]:
        cursor = (
            self._db.messages.find({"session_id": session_id}, {"_id": 0})
            .sort("timestamp", -1)
            .limit(limit)
        )
        msgs = await cursor.to_list(length=limit)
        return list(reversed(msgs))

    # ── Documents ─────────────────────────────────────────────────────────────
    async def store_document(self, doc_meta: dict[str, Any]) -> None:
        await self._db.documents.insert_one(doc_meta)

    async def get_document(self, document_id: str) -> Optional[dict[str, Any]]:
        return await self._db.documents.find_one(
            {"document_id": document_id}, {"_id": 0}
        )

    async def list_documents(self) -> list[dict[str, Any]]:
        cursor = self._db.documents.find({}, {"_id": 0})
        return await cursor.to_list(length=None)


# ── Factory ───────────────────────────────────────────────────────────────────

_db_instance: Optional[InMemoryStore | MongoDBStore] = None


async def get_db() -> InMemoryStore | MongoDBStore:
    """Return the database singleton, initialised on first call."""
    global _db_instance
    if _db_instance is None:
        from backend.config import get_settings
        settings = get_settings()

        if MOTOR_AVAILABLE and not settings.use_memory_fallback:
            try:
                store = MongoDBStore(settings.mongodb_uri, settings.mongodb_db_name)
                # Quick connectivity check
                await store._client.admin.command("ping")
                logger.info("Connected to MongoDB at %s", settings.mongodb_uri)
                _db_instance = store
            except Exception as exc:
                logger.warning(
                    "MongoDB unavailable (%s) — falling back to in-memory store", exc
                )
                _db_instance = InMemoryStore()
        else:
            logger.info("Using in-memory store (USE_MEMORY_FALLBACK=true or motor not available)")
            _db_instance = InMemoryStore()

    return _db_instance
