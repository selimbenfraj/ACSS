"""Thread-safe, bounded in-memory serving metrics; no request payloads retained."""

from __future__ import annotations

from collections import Counter, OrderedDict, deque
from datetime import datetime, timezone
import math
import re
import threading
import time
from typing import Any

from backend.app.services.classification_service import ClassifierMetadata, SUPPORTED_LABELS


ALLOWED_METHODS = frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"})
CONFIDENCE_BUCKETS = ("0.0-0.5", "0.5-0.75", "0.75-0.9", "0.9-1.0")
ALLOWED_ENDPOINTS = frozenset(
    {
        "/api/v1/ai/classify",
        "/api/v1/monitoring/summary",
        "/api/v1/monitoring/requests",
        "/api/v1/monitoring/latency",
        "/api/v1/monitoring/models",
        "/api/v1/monitoring/predictions",
        "/api/v1/monitoring/errors",
        "/api/v1/monitoring/health",
        "/health",
        "/health/live",
        "/ready",
        "/health/ready",
        "/startup",
        "/unmatched",
        "/other",
    }
)
ALLOWED_ERROR_TYPES = frozenset(
    {
        "HTTP_4XX",
        "HTTP_5XX",
        "CLIENT_DISCONNECT",
        "UNHANDLED_SERVER_ERROR",
        "VALIDATION_ERROR",
        "PREDICTION_EXECUTION_ERROR",
        "PREDICTION_OUTPUT_ERROR",
        "MODEL_LOAD_ERROR",
        "MODEL_RESOLUTION_ERROR",
        "OTHER",
    }
)
MAX_MODEL_VERSIONS = 32


def _percentile(samples: list[float], percentile: float) -> float | None:
    if not samples:
        return None
    ordered = sorted(samples)
    # Nearest-rank percentile, defined for small samples as well as large ones.
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return round(ordered[index], 3)


def _safe_identity(value: str, *, maximum: int = 100) -> str:
    if not isinstance(value, str) or not value or len(value) > maximum:
        return "other"
    if not re.fullmatch(r"[A-Za-z0-9_.:@+-]+", value):
        return "other"
    return value


class MetricsCollector:
    """Collect process counters and bounded rolling latency/prediction samples."""

    def __init__(
        self,
        *,
        latency_window_seconds: int = 900,
        max_observations: int = 5_000,
        clock: Any = time.time,
    ) -> None:
        if isinstance(latency_window_seconds, bool) or not isinstance(latency_window_seconds, int) or latency_window_seconds < 1:
            raise ValueError("latency_window_seconds must be a positive integer")
        if isinstance(max_observations, bool) or not isinstance(max_observations, int) or max_observations < 1:
            raise ValueError("max_observations must be a positive integer")
        self.latency_window_seconds = latency_window_seconds
        self.max_observations = max_observations
        self._clock = clock
        self._started_monotonic = time.monotonic()
        self._started_at = datetime.now(timezone.utc)
        self._lock = threading.RLock()
        self._request_latencies: deque[tuple[float, float]] = deque(maxlen=max_observations)
        self._models: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
        self._active_model: ClassifierMetadata | None = None
        self._model_load_status = "not_loaded"
        self._model_load_duration_ms: float | None = None
        self._model_loads_total = 0
        self._model_load_failures = 0
        self._requests_total = 0
        self._successful_requests = 0
        self._failed_requests = 0
        self._requests_by_status: Counter[str] = Counter()
        self._errors_by_type: Counter[str] = Counter()
        self._errors_by_endpoint: Counter[str] = Counter()
        self._persistence_dropped_events = 0
        self._storage_errors = 0
        self._confidence_buckets: Counter[str] = Counter()

    def _model_entry(self, name: str, version: str) -> dict[str, Any]:
        key = (_safe_identity(name), _safe_identity(version, maximum=64))
        if key not in self._models:
            if len(self._models) >= MAX_MODEL_VERSIONS:
                oldest = next(iter(self._models))
                if self._active_model and oldest == (
                    _safe_identity(self._active_model.model_name),
                    _safe_identity(self._active_model.model_version, maximum=64),
                ) and len(self._models) > 1:
                    self._models.move_to_end(oldest)
                    oldest = next(iter(self._models))
                self._models.pop(oldest)
            self._models[key] = {
                "model_name": key[0],
                "model_version": key[1],
                "prediction_count": 0,
                "prediction_errors": 0,
                "class_counts": Counter(),
                "latencies": deque(maxlen=self.max_observations),
                "error_count_by_type": Counter(),
            }
        self._models.move_to_end(key)
        return self._models[key]

    def _prune_latencies(self, now: float) -> None:
        cutoff = now - self.latency_window_seconds
        while self._request_latencies and self._request_latencies[0][0] < cutoff:
            self._request_latencies.popleft()

    def record_request(
        self,
        *,
        method: str,
        endpoint: str,
        status_code: int,
        duration_ms: float,
        timestamp: float | None = None,
        model_name: str | None = None,
        model_version: str | None = None,
        predicted_label: str | None = None,
        prediction_latency_ms: float | None = None,
        error_type: str | None = None,
    ) -> dict[str, Any]:
        """Record aggregate-safe dimensions and return a persistence event."""
        if isinstance(duration_ms, bool) or not isinstance(duration_ms, (int, float)) or not math.isfinite(duration_ms) or duration_ms < 0:
            duration_ms = 0.0
        if not isinstance(status_code, int) or isinstance(status_code, bool) or not 100 <= status_code <= 599:
            status_code = 500
        method = method.upper() if isinstance(method, str) else "OTHER"
        if method not in ALLOWED_METHODS:
            method = "OTHER"
        if endpoint not in ALLOWED_ENDPOINTS:
            endpoint = "/other"
        moment = self._clock() if timestamp is None else timestamp
        safe_error = error_type if error_type in ALLOWED_ERROR_TYPES else None
        safe_name = _safe_identity(model_name) if model_name else ""
        safe_version = _safe_identity(model_version, maximum=64) if model_version else ""
        safe_label = predicted_label if predicted_label in SUPPORTED_LABELS else ""
        if prediction_latency_ms is not None and (
            isinstance(prediction_latency_ms, bool)
            or not isinstance(prediction_latency_ms, (int, float))
            or not math.isfinite(prediction_latency_ms)
            or prediction_latency_ms < 0
        ):
            prediction_latency_ms = None
        with self._lock:
            self._requests_total += 1
            self._requests_by_status[str(status_code)] += 1
            if status_code < 400:
                self._successful_requests += 1
            else:
                self._failed_requests += 1
                safe_error = safe_error or ("HTTP_4XX" if status_code < 500 else "HTTP_5XX")
                self._errors_by_type[safe_error] += 1
                self._errors_by_endpoint[endpoint] += 1
            self._request_latencies.append((moment, float(duration_ms)))
            self._prune_latencies(moment)
            if safe_name and safe_version and (safe_label or safe_error in {"PREDICTION_EXECUTION_ERROR", "PREDICTION_OUTPUT_ERROR"}):
                model = self._model_entry(safe_name, safe_version)
                if safe_label:
                    model["prediction_count"] += 1
                    model["class_counts"][safe_label] += 1
                    model["latencies"].append((moment, float(prediction_latency_ms or duration_ms)))
                elif safe_error in {"PREDICTION_EXECUTION_ERROR", "PREDICTION_OUTPUT_ERROR"}:
                    model["prediction_errors"] += 1
                    model["error_count_by_type"][safe_error] += 1
        return {
            "event_type": "request",
            "timestamp": datetime.fromtimestamp(moment, timezone.utc).isoformat(),
            "endpoint": endpoint,
            "method": method,
            "status_code": status_code,
            "model_name": safe_name,
            "model_version": safe_version,
            "predicted_label": safe_label,
            "error_type": safe_error or "",
            "request_count": 1,
            "successful_requests": int(status_code < 400),
            "failed_requests": int(status_code >= 400),
            "request_latency_sum_ms": float(duration_ms),
            "prediction_count": int(bool(safe_label)),
            "prediction_errors": int(safe_error in {"PREDICTION_EXECUTION_ERROR", "PREDICTION_OUTPUT_ERROR"}),
            "prediction_latency_sum_ms": float(prediction_latency_ms or 0.0) if safe_label or safe_error else 0.0,
            "model_load_count": 0,
            "model_load_failures": 0,
            "model_load_latency_sum_ms": 0.0,
        }

    def record_model_load(
        self,
        metadata: ClassifierMetadata | None,
        *,
        duration_ms: float,
        success: bool,
        timestamp: float | None = None,
        error_type: str | None = None,
    ) -> dict[str, Any]:
        moment = self._clock() if timestamp is None else timestamp
        duration = float(duration_ms) if isinstance(duration_ms, (int, float)) and math.isfinite(duration_ms) and duration_ms >= 0 else 0.0
        success = bool(success and metadata is not None)
        safe_error = error_type if error_type in ALLOWED_ERROR_TYPES else "MODEL_LOAD_ERROR"
        with self._lock:
            self._model_loads_total += 1
            self._model_load_status = "ready" if success and metadata is not None else "failed"
            self._model_load_duration_ms = duration
            self._active_model = metadata if success else None
            if not success:
                self._model_load_failures += 1
                self._errors_by_type[safe_error] += 1
                self._errors_by_endpoint["/startup"] += 1
            if metadata is not None:
                self._model_entry(metadata.model_name, metadata.model_version)
        return {
            "event_type": "model_load",
            "timestamp": datetime.fromtimestamp(moment, timezone.utc).isoformat(),
            "endpoint": "/startup",
            "method": "SYSTEM",
            "status_code": 200 if success else 500,
            "model_name": _safe_identity(metadata.model_name) if metadata else "",
            "model_version": _safe_identity(metadata.model_version, maximum=64) if metadata else "",
            "predicted_label": "",
            "error_type": "" if success else safe_error,
            "request_count": 0,
            "successful_requests": 0,
            "failed_requests": 0,
            "request_latency_sum_ms": 0.0,
            "prediction_count": 0,
            "prediction_errors": 0,
            "prediction_latency_sum_ms": 0.0,
            "model_load_count": 1,
            "model_load_failures": int(not success),
            "model_load_latency_sum_ms": duration,
        }

    def record_confidence(self, confidence: object) -> str | None:
        """Count a bounded confidence bucket; never retain the score or text."""
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0.0 <= float(confidence) <= 1.0
        ):
            return None
        value = float(confidence)
        if value < 0.5:
            bucket = CONFIDENCE_BUCKETS[0]
        elif value < 0.75:
            bucket = CONFIDENCE_BUCKETS[1]
        elif value < 0.9:
            bucket = CONFIDENCE_BUCKETS[2]
        else:
            bucket = CONFIDENCE_BUCKETS[3]
        with self._lock:
            self._confidence_buckets[bucket] += 1
        return bucket

    def record_storage_drop(self, count: int = 1) -> None:
        with self._lock:
            self._persistence_dropped_events += max(int(count), 0)

    def record_storage_error(self) -> None:
        with self._lock:
            self._storage_errors += 1

    def snapshot(self) -> dict[str, Any]:
        now = self._clock()
        with self._lock:
            self._prune_latencies(now)
            latency = [value for _, value in self._request_latencies]
            total = self._requests_total
            models = []
            for entry in self._models.values():
                model_latencies = [value for timestamp, value in entry["latencies"] if timestamp >= now - self.latency_window_seconds]
                count = entry["prediction_count"]
                classes = {
                    label: int(entry["class_counts"].get(label, 0))
                    for label in sorted(SUPPORTED_LABELS)
                }
                models.append(
                    {
                        "model_name": entry["model_name"],
                        "model_version": entry["model_version"],
                        "prediction_count": count,
                        "prediction_errors": entry["prediction_errors"],
                        "error_rate": round(entry["prediction_errors"] / max(count + entry["prediction_errors"], 1), 6),
                        "class_counts": classes,
                        "class_proportions": {
                            label: round(value / count, 6) if count else 0.0
                            for label, value in classes.items()
                        },
                        "average_prediction_latency_ms": round(sum(model_latencies) / len(model_latencies), 3) if model_latencies else None,
                        "p50_prediction_latency_ms": _percentile(model_latencies, 0.50),
                        "p95_prediction_latency_ms": _percentile(model_latencies, 0.95),
                        "p99_prediction_latency_ms": _percentile(model_latencies, 0.99),
                    }
                )
            active = None
            if self._active_model is not None:
                active = {
                    "model_name": _safe_identity(self._active_model.model_name),
                    "model_version": _safe_identity(self._active_model.model_version, maximum=64),
                    "dataset_provenance": _safe_identity(self._active_model.dataset_provenance),
                    "development_only": self._active_model.development_only,
                }
            error_rate = round(self._failed_requests / total, 6) if total else 0.0
            return {
                "started_at": self._started_at.isoformat(),
                "uptime_seconds": round(max(time.monotonic() - self._started_monotonic, 0.0), 3),
                "total_requests": total,
                "successful_requests": self._successful_requests,
                "failed_requests": self._failed_requests,
                "error_rate": error_rate,
                "requests_by_status": dict(self._requests_by_status),
                "errors_by_type": dict(self._errors_by_type),
                "errors_by_endpoint": dict(self._errors_by_endpoint),
                "average_latency_ms": round(sum(latency) / len(latency), 3) if latency else None,
                "p50_latency_ms": _percentile(latency, 0.50),
                "p95_latency_ms": _percentile(latency, 0.95),
                "p99_latency_ms": _percentile(latency, 0.99),
                "latency_window_seconds": self.latency_window_seconds,
                "latency_observations": len(latency),
                "model_load_status": self._model_load_status,
                "model_loads_total": self._model_loads_total,
                "model_load_failures": self._model_load_failures,
                "model_load_duration_ms": self._model_load_duration_ms,
                "active_model": active,
                "models": models,
                "persistence_dropped_events": self._persistence_dropped_events,
                "storage_errors": self._storage_errors,
                "confidence_histogram": dict(self._confidence_buckets),
            }
