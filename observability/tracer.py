"""
ContextForge RAG — Pipeline Tracer

Records step-by-step execution traces for the agent pipeline.
Traces are stored in memory and exposed via the /metrics endpoint.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Deque

logger = logging.getLogger(__name__)


@dataclass
class PipelineStep:
    """A single recorded pipeline step."""
    request_id: str
    agent_name: str
    started_at: datetime
    completed_at: Optional[datetime] = None
    duration_ms: Optional[float] = None
    success: bool = True
    error: Optional[str] = None


@dataclass
class PipelineTrace:
    """Full trace for one request."""
    request_id: str
    started_at: datetime = field(default_factory=datetime.utcnow)
    steps: list[PipelineStep] = field(default_factory=list)
    total_duration_ms: Optional[float] = None
    success: bool = True


class PipelineTracer:
    """
    In-memory pipeline tracer.

    Keeps the last N traces in a circular buffer for the /metrics endpoint.
    """

    def __init__(self, max_traces: int = 100) -> None:
        self._traces: Deque[PipelineTrace] = deque(maxlen=max_traces)
        self._active: dict[str, PipelineTrace] = {}
        self._active_steps: dict[str, PipelineStep] = {}

    def start_pipeline(self, request_id: str) -> None:
        trace = PipelineTrace(request_id=request_id)
        self._active[request_id] = trace

    def start_step(self, agent_name: str, request_id: str) -> None:
        step = PipelineStep(
            request_id=request_id,
            agent_name=agent_name,
            started_at=datetime.utcnow(),
        )
        key = f"{request_id}:{agent_name}"
        self._active_steps[key] = step

    def complete_step(
        self,
        agent_name: str,
        request_id: str,
        success: bool = True,
        duration_ms: float = 0.0,
        error: Optional[str] = None,
    ) -> None:
        key = f"{request_id}:{agent_name}"
        step = self._active_steps.pop(key, None)
        if step is None:
            step = PipelineStep(
                request_id=request_id,
                agent_name=agent_name,
                started_at=datetime.utcnow(),
            )
        step.completed_at = datetime.utcnow()
        step.duration_ms = duration_ms
        step.success = success
        step.error = error

        trace = self._active.get(request_id)
        if trace:
            trace.steps.append(step)

    def complete_pipeline(
        self, request_id: str, total_duration_ms: float, success: bool = True
    ) -> None:
        trace = self._active.pop(request_id, None)
        if trace:
            trace.total_duration_ms = total_duration_ms
            trace.success = success
            self._traces.append(trace)

    def get_recent_traces(self, n: int = 20) -> list[dict]:
        """Return the last n traces as serialisable dicts."""
        result = []
        for trace in list(self._traces)[-n:]:
            result.append(
                {
                    "request_id": trace.request_id,
                    "started_at": trace.started_at.isoformat(),
                    "total_duration_ms": trace.total_duration_ms,
                    "success": trace.success,
                    "steps": [
                        {
                            "agent": s.agent_name,
                            "duration_ms": s.duration_ms,
                            "success": s.success,
                            "error": s.error,
                        }
                        for s in trace.steps
                    ],
                }
            )
        return result


# ── Global singleton ──────────────────────────────────────────────────────────

_tracer: PipelineTracer | None = None


def get_tracer() -> PipelineTracer:
    global _tracer
    if _tracer is None:
        _tracer = PipelineTracer()
    return _tracer
