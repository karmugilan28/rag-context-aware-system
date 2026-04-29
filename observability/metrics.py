"""
ContextForge RAG — Metrics Store

Tracks system-wide metrics:
- Request counts and latencies
- Retrieval quality stats
- Confidence scores
- Token budget usage
- Hallucination rates
"""

from __future__ import annotations

import time
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional
import statistics

logger = logging.getLogger(__name__)


@dataclass
class RequestMetric:
    """Metrics for a single request."""
    latency_ms: float
    chunk_count: int
    confidence_score: float
    hallucination_risk: str  # low | medium | high
    budget_used_pct: float
    success: bool
    timestamp: float = field(default_factory=time.time)


class MetricsStore:
    """
    In-memory metrics store with rolling window statistics.
    """

    def __init__(self, window_size: int = 500) -> None:
        self._requests: Deque[RequestMetric] = deque(maxlen=window_size)
        self._start_time: float = time.time()
        self._total_requests: int = 0
        self._ingested_documents: int = 0

    def record_request(self, metric: RequestMetric) -> None:
        """Record a completed request."""
        self._requests.append(metric)
        self._total_requests += 1

    def record_ingestion(self) -> None:
        """Increment the document ingestion counter."""
        self._ingested_documents += 1

    def summary(self) -> dict:
        """Compute summary statistics over the rolling window."""
        records = list(self._requests)
        if not records:
            return {
                "total_requests": self._total_requests,
                "window_requests": 0,
                "avg_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "avg_retrieved_chunks": 0.0,
                "avg_confidence_score": 0.0,
                "hallucination_rate": 0.0,
                "token_budget_hit_rate": 0.0,
                "success_rate": 1.0,
                "ingested_documents": self._ingested_documents,
                "uptime_seconds": time.time() - self._start_time,
            }

        latencies = [r.latency_ms for r in records]
        latencies_sorted = sorted(latencies)
        p95_idx = int(len(latencies_sorted) * 0.95)

        high_hallucination = sum(1 for r in records if r.hallucination_risk == "high")
        budget_exceeded = sum(1 for r in records if r.budget_used_pct > 0.85)
        failed = sum(1 for r in records if not r.success)

        return {
            "total_requests": self._total_requests,
            "window_requests": len(records),
            "avg_latency_ms": round(statistics.mean(latencies), 1),
            "p95_latency_ms": round(latencies_sorted[p95_idx], 1),
            "avg_retrieved_chunks": round(
                statistics.mean(r.chunk_count for r in records), 2
            ),
            "avg_confidence_score": round(
                statistics.mean(r.confidence_score for r in records), 3
            ),
            "hallucination_rate": round(high_hallucination / len(records), 3),
            "token_budget_hit_rate": round(budget_exceeded / len(records), 3),
            "success_rate": round((len(records) - failed) / len(records), 3),
            "ingested_documents": self._ingested_documents,
            "uptime_seconds": round(time.time() - self._start_time, 1),
        }


# ── Global singleton ──────────────────────────────────────────────────────────

_metrics: MetricsStore | None = None


def get_metrics() -> MetricsStore:
    global _metrics
    if _metrics is None:
        _metrics = MetricsStore()
    return _metrics
