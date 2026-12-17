"""Process-local aggregate RAG counters; never retain prompts or document text."""

from __future__ import annotations

from collections import Counter
import threading


class RagMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Counter[str] = Counter()
        self._latencies: dict[str, list[float]] = {"ingestion": [], "retrieval": [], "generation": []}
        self._limit = 5000

    def record(self, event: str, *, duration_ms: float | None = None, amount: int = 1) -> None:
        allowed = {"ingestion_success", "ingestion_failure", "published_documents", "indexed_chunks", "retrieval", "empty_retrieval", "generation", "generation_failure", "generation_retry", "citation_failure", "insufficient_evidence", "draft_acceptance", "draft_edit", "draft_rejection", "cross_lane_denial"}
        if event not in allowed:
            raise ValueError("unsupported aggregate RAG metric")
        if isinstance(amount, bool) or not isinstance(amount, int) or amount < 1:
            raise ValueError("aggregate amount must be a positive integer")
        with self._lock:
            self._counts[event] += amount
            kind = "ingestion" if event.startswith("ingestion") else "retrieval" if "retrieval" in event else "generation" if "generation" in event or "citation" in event or "evidence" in event else None
            if kind and duration_ms is not None and duration_ms >= 0:
                values = self._latencies[kind]
                values.append(float(duration_ms))
                del values[:-self._limit]

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "scope": "process_local",
                "counts": dict(self._counts),
                "latency_ms": {name: {"observations": len(values), "mean": (sum(values) / len(values) if values else None), "p50": (sorted(values)[len(values) // 2] if values else None), "p95": (sorted(values)[min(len(values) - 1, int(len(values) * 0.95))] if values else None)} for name, values in self._latencies.items()},
            }


rag_metrics = RagMetrics()
