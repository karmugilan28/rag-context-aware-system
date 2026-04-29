# ContextForge RAG — API Reference

Base URL: `http://localhost:8000`

Interactive docs: `http://localhost:8000/docs` (Swagger UI)

---

## Endpoints

### `GET /`
Root endpoint — returns system info.

**Response**
```json
{
  "name": "ContextForge RAG API",
  "version": "1.0.0",
  "status": "running",
  "indexed_chunks": 124,
  "docs": "/docs"
}
```

---

### `POST /ingest`
Upload and ingest a document into the knowledge base.

**Content-Type:** `multipart/form-data`

| Field | Type | Required | Description |
|---|---|---|---|
| `file` | File | ✅ | Document to ingest (PDF, TXT, DOCX, MD, HTML) |
| `tags` | string | — | Comma-separated tags (e.g. `"finance,q3"`) |

**Max file size:** 50 MB  
**Supported types:** `.pdf`, `.txt`, `.md`, `.docx`, `.html`, `.htm`, `.rst`

**Response 200**
```json
{
  "success": true,
  "document_id": "3f2a1b4c-...",
  "filename": "report.pdf",
  "chunk_count": 42,
  "message": "Successfully ingested 'report.pdf' into 42 chunks."
}
```

**Error 400** — Unsupported file type  
**Error 413** — File too large  
**Error 422** — Cannot extract text from file

---

### `GET /ingest/documents`
List all ingested documents.

**Response 200**
```json
{
  "documents": [
    {
      "document_id": "3f2a1b4c-...",
      "filename": "report.pdf",
      "chunk_count": 42,
      "size_bytes": 204800,
      "tags": ["finance"]
    }
  ],
  "count": 1
}
```

---

### `POST /chat`
Send a query through the full 4-agent RAG pipeline.

**Request Body**
```json
{
  "session_id": "my-session-123",   // optional — auto-generated if omitted
  "query": "What is RAG?",           // required, 1-4096 chars
  "stream": false                    // optional (not yet implemented)
}
```

**Response 200**
```json
{
  "session_id": "my-session-123",
  "query": "What is RAG?",
  "answer": "Retrieval-Augmented Generation (RAG) is...",
  "retrieved_chunks": [
    {
      "chunk_id": "abc123",
      "document_id": "3f2a1b4c-...",
      "text": "RAG is a framework that...",
      "semantic_score": 0.87,
      "bm25_score": 3.2,
      "final_score": 0.91,
      "rerank_score": 4.2,
      "metadata": {"filename": "report.pdf"}
    }
  ],
  "agent_traces": [
    {"agent_name": "retriever_agent", "status": "completed", "duration_ms": 145.2},
    {"agent_name": "context_manager_agent", "status": "completed", "duration_ms": 32.1},
    {"agent_name": "response_generator_agent", "status": "completed", "duration_ms": 1821.4},
    {"agent_name": "validator_agent", "status": "completed", "duration_ms": 18.7}
  ],
  "guardrail": {
    "passed": true,
    "confidence_score": 0.87,
    "grounding_score": 0.91,
    "hallucination_risk": "low",
    "flags": []
  },
  "context_snapshot": {
    "system_tokens": 285,
    "user_tokens": 120,
    "retrieved_tokens": 1936,
    "total_tokens": 2341,
    "budget_used_pct": 0.39,
    "compressed": false
  },
  "latency_ms": 2017.4,
  "timestamp": "2024-01-01T12:00:00Z"
}
```

**Error 400** — Empty query / prompt injection detected  
**Error 500** — Pipeline failure

---

### `GET /context/{session_id}`
Inspect conversation history for a session.

**Response 200**
```json
{
  "session_id": "my-session-123",
  "turn_count": 5,
  "created_at": "2024-01-01T11:00:00Z",
  "last_updated": "2024-01-01T12:00:00Z",
  "messages": [
    {"role": "user", "content": "What is RAG?", "timestamp": "..."},
    {"role": "assistant", "content": "RAG is...", "timestamp": "..."}
  ],
  "token_analysis": {
    "conversation_history_tokens": 340,
    "history_budget": 1000,
    "budget_used_pct": 0.34
  }
}
```

**Error 404** — Session not found

---

### `DELETE /context/{session_id}`
Clear all messages in a session (does not delete documents).

**Response 200**
```json
{"status": "cleared", "session_id": "my-session-123"}
```

---

### `GET /health`
Health check for all system components.

**Response 200**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "components": {
    "vector_store": "healthy (124 chunks)",
    "bm25_index": "healthy (124 chunks)",
    "database": "healthy"
  },
  "timestamp": "2024-01-01T12:00:00Z"
}
```

**status values:** `healthy` | `degraded` | `unhealthy`

---

### `GET /metrics`
Rolling-window performance metrics.

**Response 200**
```json
{
  "total_requests": 142,
  "window_requests": 50,
  "avg_latency_ms": 1823.4,
  "p95_latency_ms": 3211.0,
  "avg_retrieved_chunks": 3.2,
  "avg_confidence_score": 0.78,
  "hallucination_rate": 0.04,
  "token_budget_hit_rate": 0.08,
  "success_rate": 0.98,
  "ingested_documents": 7,
  "uptime_seconds": 3600.1
}
```

---

### `GET /metrics/traces`
Recent pipeline execution traces.

**Query Parameters**

| Param | Default | Description |
|---|---|---|
| `n` | 10 | Number of traces to return (max 50) |

**Response 200**
```json
{
  "traces": [
    {
      "request_id": "abc123",
      "started_at": "2024-01-01T12:00:00Z",
      "total_duration_ms": 2017.4,
      "success": true,
      "steps": [
        {"agent": "retriever_agent", "duration_ms": 145.2, "success": true, "error": null},
        {"agent": "context_manager_agent", "duration_ms": 32.1, "success": true, "error": null},
        {"agent": "response_generator_agent", "duration_ms": 1821.4, "success": true, "error": null},
        {"agent": "validator_agent", "duration_ms": 18.7, "success": true, "error": null}
      ]
    }
  ],
  "count": 1
}
```

---

## Error Response Format

All errors return a consistent JSON format:

```json
{
  "detail": "Human-readable error message"
}
```

---

## Authentication

This version does not include authentication. For production deployment, add an API key middleware in `backend/main.py`.
