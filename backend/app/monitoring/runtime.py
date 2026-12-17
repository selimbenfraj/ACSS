"""Non-blocking persistence worker and request-scoped monitoring annotations."""

from __future__ import annotations

import logging
from queue import Empty, Full, Queue
import threading
import time
from typing import Any

from backend.app.config import ACSSSettings, get_settings
from backend.app.monitoring.metrics import MetricsCollector
from backend.app.monitoring.storage import (
    MonitoringStore,
    SQLiteMonitoringStore,
    UnavailableMonitoringStore,
)


logger = logging.getLogger(__name__)
QUEUE_CAPACITY = 10_000
BATCH_SIZE = 250


class MonitoringRuntime:
    """Own in-memory metrics and a bounded queue drained by a SQLite worker."""

    def __init__(
        self,
        *,
        collector: MetricsCollector | None = None,
        store: MonitoringStore | None = None,
        queue_capacity: int = QUEUE_CAPACITY,
        settings: ACSSSettings | None = None,
    ) -> None:
        if (
            isinstance(queue_capacity, bool)
            or not isinstance(queue_capacity, int)
            or not 1 <= queue_capacity <= 100_000
        ):
            raise ValueError("queue_capacity must be between 1 and 100000")
        self.collector = collector or MetricsCollector()
        self.settings = settings or get_settings()
        db_path = self.settings.monitoring_db
        try:
            self.store = store or SQLiteMonitoringStore(
                db_path,
                busy_timeout_ms=self.settings.monitoring_busy_timeout_ms,
                retention_days=self.settings.monitoring_retention_days,
                retention_batch_size=self.settings.monitoring_retention_batch_size,
            )
        except Exception as exc:
            self.store = UnavailableMonitoringStore()
            self.collector.record_storage_error()
            logger.warning(
                "monitoring storage configuration rejected",
                extra={"error_type": type(exc).__name__},
            )
        self._queue: Queue[dict[str, Any]] = Queue(maxsize=queue_capacity)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._started = False
        self._storage_available = False
        self._initialized = threading.Event()

    def start(self, *, initialization_wait_seconds: float = 0.25) -> None:
        with self._lock:
            if self._started or (self._thread is not None and self._thread.is_alive()):
                return
            self._started = True
            self._stop.clear()
            self._initialized.clear()
            self._thread = threading.Thread(
                target=self._write_loop,
                name="acss-monitoring-writer",
                daemon=True,
            )
            try:
                self._thread.start()
            except Exception as exc:
                self._started = False
                self._storage_available = False
                self.collector.record_storage_error()
                logger.warning(
                    "monitoring writer could not start",
                    extra={"error_type": type(exc).__name__},
                )
                return
        # Bound startup waiting. If SQLite is unavailable or slow, classification
        # proceeds while monitoring reports degraded until initialization ends.
        self._initialized.wait(max(initialization_wait_seconds, 0.0))

    def stop(self, *, timeout_seconds: float | None = None) -> bool:
        if timeout_seconds is None:
            timeout_seconds = self.settings.monitoring_shutdown_timeout_seconds
        timeout_seconds = min(max(timeout_seconds, 0.0), 60.0)
        with self._lock:
            self._started = False
            self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout_seconds)
            if thread.is_alive():
                logger.warning(
                    "monitoring writer shutdown timed out",
                    extra={"pending_events": self._queue.qsize()},
                )
                return False
        with self._lock:
            self._thread = None
            self._storage_available = False
        counters = self.collector.snapshot()
        return (
            self._queue.unfinished_tasks == 0
            and counters["persistence_dropped_events"] == 0
            and counters["storage_errors"] == 0
        )

    def flush(self, *, timeout_seconds: float = 3.0) -> bool:
        """Wait briefly for queued aggregate writes; intended for tests/shutdown."""
        deadline = time.monotonic() + max(timeout_seconds, 0.0)
        while time.monotonic() < deadline:
            if self._queue.unfinished_tasks == 0:
                return True
            time.sleep(0.005)
        return self._queue.unfinished_tasks == 0

    def _write_loop(self) -> None:
        try:
            self.store.initialize()
            self._storage_available = True
        except Exception as exc:
            self._storage_available = False
            self.collector.record_storage_error()
            logger.warning(
                "monitoring storage initialization failed",
                extra={"error_type": type(exc).__name__},
            )
        finally:
            self._initialized.set()
        while not self._stop.is_set() or not self._queue.empty():
            try:
                first = self._queue.get(timeout=0.1)
            except Empty:
                continue
            batch = [first]
            while len(batch) < BATCH_SIZE:
                try:
                    batch.append(self._queue.get_nowait())
                except Empty:
                    break
            try:
                if not self._storage_available:
                    self.store.initialize()
                self.store.write_batch(batch)
                self._storage_available = True
            except Exception as exc:
                self._storage_available = False
                self.collector.record_storage_error()
                logger.warning(
                    "monitoring aggregate persistence failed",
                    extra={"error_type": type(exc).__name__},
                )
                self.collector.record_storage_drop(len(batch))
            finally:
                for _ in batch:
                    self._queue.task_done()

    def enqueue(self, event: dict[str, Any]) -> None:
        if not self._started:
            return
        try:
            self._queue.put_nowait(event)
        except Full:
            self.collector.record_storage_drop()

    def record_request(self, **values: Any) -> None:
        event = self.collector.record_request(**values)
        self.enqueue(event)

    def record_model_load(
        self,
        metadata,
        *,
        duration_ms: float,
        success: bool,
        error_type: str | None = None,
    ) -> None:
        event = self.collector.record_model_load(
            metadata,
            duration_ms=duration_ms,
            success=success,
            error_type=error_type,
        )
        self.enqueue(event)

    def record_confidence(self, confidence: object) -> str | None:
        """Record an aggregate confidence bucket without persisting raw scores."""
        return self.collector.record_confidence(confidence)

    def snapshot(self) -> dict[str, Any]:
        result = self.collector.snapshot()
        result["storage_available"] = self._storage_available
        result["storage_status"] = self.storage_status
        result["pending_persistence_events"] = self._queue.qsize()
        return result

    @property
    def storage_status(self) -> str:
        if not self._started:
            return "stopped"
        if not self._storage_available:
            return "degraded"
        snapshot = self.collector.snapshot()
        if snapshot["persistence_dropped_events"] or snapshot["storage_errors"]:
            return "degraded"
        return "available"

    def _query(self, method: str, *, since_minutes: int, limit: int) -> list[dict[str, Any]]:
        if not self._storage_available:
            return []
        try:
            return getattr(self.store, method)(since_minutes=since_minutes, limit=limit)
        except Exception as exc:
            self._storage_available = False
            self.collector.record_storage_error()
            logger.warning(
                "monitoring aggregate query failed",
                extra={"error_type": type(exc).__name__},
            )
            return []

    def request_aggregates(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]:
        return self._query("request_aggregates", since_minutes=since_minutes, limit=limit)

    def model_aggregates(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]:
        return self._query("model_aggregates", since_minutes=since_minutes, limit=limit)

    def prediction_aggregates(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]:
        return self._query("prediction_aggregates", since_minutes=since_minutes, limit=limit)

    def prediction_timeline(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]:
        return self._query("prediction_timeline", since_minutes=since_minutes, limit=limit)

    def error_aggregates(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]:
        return self._query("error_aggregates", since_minutes=since_minutes, limit=limit)


class MonitoringRequestContext:
    """Attach only aggregate-safe model data to the current ASGI request scope."""

    def __init__(self, request: Any) -> None:
        self._request = request

    def record_prediction(
        self,
        *,
        model_name: str,
        model_version: str,
        label: str,
        latency_ms: float,
    ) -> None:
        self._request.state.acss_monitoring = {
            "model_name": model_name,
            "model_version": model_version,
            "predicted_label": label,
            "prediction_latency_ms": latency_ms,
        }

    def record_prediction_error(
        self,
        *,
        model_name: str,
        model_version: str,
        error_type: str,
        latency_ms: float,
    ) -> None:
        self._request.state.acss_monitoring = {
            "model_name": model_name,
            "model_version": model_version,
            "error_type": error_type,
            "prediction_latency_ms": latency_ms,
        }

    def record_validation_error(self) -> None:
        self._request.state.acss_monitoring = {"error_type": "VALIDATION_ERROR"}
