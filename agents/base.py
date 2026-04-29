"""
ContextForge RAG — Base Agent

All agents inherit from BaseAgent which provides:
- Structured input/output via Pydantic
- Timing + tracing
- Standardised error handling
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Generic, TypeVar

from pydantic import BaseModel

logger = logging.getLogger(__name__)

InputT = TypeVar("InputT", bound=BaseModel)
OutputT = TypeVar("OutputT", bound=BaseModel)


class AgentInput(BaseModel):
    """Base class for all agent inputs."""
    request_id: str = ""


class AgentOutput(BaseModel):
    """Base class for all agent outputs."""
    request_id: str = ""
    success: bool = True
    error: str = ""
    duration_ms: float = 0.0


class BaseAgent(ABC):
    """
    Abstract base class for all ContextForge agents.

    Each agent:
    1. Receives a typed input
    2. Executes its specialised logic
    3. Returns a typed output with timing info
    4. Logs all steps for observability
    """

    name: str = "base_agent"

    async def run(self, input_data: AgentInput) -> AgentOutput:
        """Execute the agent with timing and error handling."""
        from observability.tracer import get_tracer
        tracer = get_tracer()

        start = time.perf_counter()
        started_at = datetime.utcnow()
        tracer.start_step(self.name, input_data.request_id)

        logger.info("[%s] Starting (request=%s)", self.name, input_data.request_id)

        try:
            output = await self._execute(input_data)
            output.duration_ms = (time.perf_counter() - start) * 1000
            output.success = True

            tracer.complete_step(
                self.name,
                input_data.request_id,
                success=True,
                duration_ms=output.duration_ms,
            )
            logger.info(
                "[%s] Completed in %.1fms", self.name, output.duration_ms
            )
            return output

        except Exception as exc:
            duration_ms = (time.perf_counter() - start) * 1000
            logger.error("[%s] Failed: %s", self.name, exc, exc_info=True)
            tracer.complete_step(
                self.name,
                input_data.request_id,
                success=False,
                duration_ms=duration_ms,
                error=str(exc),
            )

            # Return a failed output rather than raising — agents should
            # fail gracefully so the orchestrator can handle it.
            return self._make_error_output(input_data.request_id, str(exc), duration_ms)

    @abstractmethod
    async def _execute(self, input_data: AgentInput) -> AgentOutput:
        """Implement agent logic here."""
        ...

    def _make_error_output(
        self, request_id: str, error: str, duration_ms: float
    ) -> AgentOutput:
        """Construct a failed AgentOutput."""
        return AgentOutput(
            request_id=request_id,
            success=False,
            error=error,
            duration_ms=duration_ms,
        )
