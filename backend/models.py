"""
ContextForge RAG — Pydantic Request/Response Models
All API contracts are defined here for schema validation and documentation.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field


# ─────────────────────────────────────────────────────────────────────────────
# Shared Enumerations
# ─────────────────────────────────────────────────────────────────────────────

class DocumentType(str, Enum):
    PDF = "pdf"
    TXT = "txt"
    DOCX = "docx"
    MD = "md"
    HTML = "html"


class AgentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


# ─────────────────────────────────────────────────────────────────────────────
# Document / Ingestion Models
# ─────────────────────────────────────────────────────────────────────────────

class DocumentMetadata(BaseModel):
    document_id: str = Field(default_factory=lambda: str(uuid4()))
    filename: str
    doc_type: DocumentType
    size_bytes: int
    chunk_count: int = 0
    ingested_at: datetime = Field(default_factory=datetime.utcnow)
    tags: list[str] = Field(default_factory=list)


class IngestResponse(BaseModel):
    success: bool
    document_id: str
    filename: str
    chunk_count: int
    message: str


class ChunkModel(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    start_char: int
    end_char: int
    chunk_index: int
    metadata: dict[str, Any] = Field(default_factory=dict)


# ─────────────────────────────────────────────────────────────────────────────
# Chat / Conversation Models
# ─────────────────────────────────────────────────────────────────────────────

class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class Message(BaseModel):
    role: MessageRole
    content: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class ChatRequest(BaseModel):
    session_id: Optional[str] = Field(
        default=None, description="Conversation session ID (auto-generated if omitted)"
    )
    query: str = Field(..., min_length=1, max_length=4096, description="User query")
    stream: bool = Field(default=False, description="Stream the response token by token")


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    text: str
    semantic_score: float
    bm25_score: float
    final_score: float
    rerank_score: Optional[float] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentTrace(BaseModel):
    agent_name: str
    status: AgentStatus
    started_at: datetime
    completed_at: Optional[datetime] = None
    duration_ms: Optional[float] = None
    input_summary: Optional[str] = None
    output_summary: Optional[str] = None
    error: Optional[str] = None


class GuardrailResult(BaseModel):
    passed: bool
    confidence_score: float
    grounding_score: float
    hallucination_risk: str  # low | medium | high
    flags: list[str] = Field(default_factory=list)


class ContextSnapshot(BaseModel):
    system_tokens: int
    user_tokens: int
    retrieved_tokens: int
    total_tokens: int
    budget_used_pct: float
    compressed: bool


class ChatResponse(BaseModel):
    session_id: str
    query: str
    answer: str
    retrieved_chunks: list[RetrievedChunk] = Field(default_factory=list)
    agent_traces: list[AgentTrace] = Field(default_factory=list)
    guardrail: GuardrailResult
    context_snapshot: ContextSnapshot
    latency_ms: float
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────────────────────────────────────
# Context Inspection Models
# ─────────────────────────────────────────────────────────────────────────────

class ConversationHistory(BaseModel):
    session_id: str
    messages: list[Message]
    turn_count: int
    created_at: datetime
    last_updated: datetime


# ─────────────────────────────────────────────────────────────────────────────
# Metrics Models
# ─────────────────────────────────────────────────────────────────────────────

class MetricsSummary(BaseModel):
    total_requests: int
    avg_latency_ms: float
    p95_latency_ms: float
    avg_retrieved_chunks: float
    avg_confidence_score: float
    hallucination_rate: float   # fraction flagged as high risk
    token_budget_hit_rate: float  # fraction where budget was exceeded
    uptime_seconds: float


class HealthResponse(BaseModel):
    status: str  # healthy | degraded | unhealthy
    version: str = "1.0.0"
    components: dict[str, str] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────────────────────────────────────
# Error Models
# ─────────────────────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
    code: Optional[str] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
