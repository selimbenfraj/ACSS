"""Read-only endpoints exposing aggregate serving metrics."""

from collections import Counter

from fastapi import APIRouter, Depends, Query, Request

from backend.app.api.dependencies import get_monitoring_runtime, require_monitoring_auth
from backend.app.monitoring.runtime import MonitoringRuntime
from backend.app.schemas.monitoring import (
    ErrorsResponse,
    LatencyResponse,
    ModelAggregateResponse,
    ModelsResponse,
    MonitoringHealthResponse,
    MonitoringSummaryResponse,
    PredictionAggregateResponse,
    PredictionTimelineResponse,
    PredictionsResponse,
    RequestsResponse,
)
from backend.app.api.dependencies_tickets import get_ticket_repository
from backend.app.repositories.ticket_repository import TicketRepository
from backend.app.schemas.tickets import TicketMetricsResponse
from backend.app.monitoring.rag_metrics import rag_metrics


router = APIRouter(dependencies=[Depends(require_monitoring_auth)])
MAX_QUERY_MINUTES = 43_200
MAX_QUERY_LIMIT = 1_000


def _request_rows(runtime: MonitoringRuntime, since_minutes: int, limit: int):
    return runtime.request_aggregates(since_minutes=since_minutes, limit=limit)


@router.get("/summary", response_model=MonitoringSummaryResponse)
def summary(runtime: MonitoringRuntime = Depends(get_monitoring_runtime)):
    return {**runtime.snapshot(), "counter_scope": "process_local"}


@router.get("/requests", response_model=RequestsResponse)
def requests(
    since_minutes: int = Query(60, ge=1, le=MAX_QUERY_MINUTES),
    limit: int = Query(100, ge=1, le=MAX_QUERY_LIMIT),
    runtime: MonitoringRuntime = Depends(get_monitoring_runtime),
):
    return {
        "since_minutes": since_minutes,
        "limit": limit,
        "storage_status": runtime.storage_status,
        "aggregation_scope": "shared_sqlite_best_effort",
        "items": _request_rows(runtime, since_minutes, limit),
    }


@router.get("/latency", response_model=LatencyResponse)
def latency(
    since_minutes: int = Query(60, ge=1, le=MAX_QUERY_MINUTES),
    limit: int = Query(100, ge=1, le=MAX_QUERY_LIMIT),
    runtime: MonitoringRuntime = Depends(get_monitoring_runtime),
):
    current = runtime.snapshot()
    return {
        "counter_scope": "process_local",
        "historical_aggregation_scope": "shared_sqlite_best_effort",
        "window_seconds": current["latency_window_seconds"],
        "observations": current["latency_observations"],
        "average_latency_ms": current["average_latency_ms"],
        "p50_latency_ms": current["p50_latency_ms"],
        "p95_latency_ms": current["p95_latency_ms"],
        "p99_latency_ms": current["p99_latency_ms"],
        "historical_request_aggregates": _request_rows(runtime, since_minutes, limit),
        "storage_status": runtime.storage_status,
    }


@router.get("/models", response_model=ModelsResponse)
def models(
    since_minutes: int = Query(60, ge=1, le=MAX_QUERY_MINUTES),
    limit: int = Query(100, ge=1, le=MAX_QUERY_LIMIT),
    runtime: MonitoringRuntime = Depends(get_monitoring_runtime),
):
    snapshot = runtime.snapshot()
    active = snapshot["active_model"]
    persisted = runtime.model_aggregates(since_minutes=since_minutes, limit=limit)
    persisted_predictions = runtime.prediction_aggregates(
        since_minutes=since_minutes, limit=limit * 4
    )
    keys = {
        (item["model_name"], item["model_version"]) for item in persisted
    }
    if active:
        keys.add((active["model_name"], active["model_version"]))
    persisted_by_key = {
        (item["model_name"], item["model_version"]): item for item in persisted
    }
    result = []
    for name, version in sorted(keys)[:limit]:
        stored = persisted_by_key.get((name, version), {})
        prediction_count = stored.get("prediction_count", 0)
        prediction_errors = stored.get("prediction_errors", 0)
        class_counts = {
            label: 0 for label in ("Incident", "Request", "Problem", "Change")
        }
        class_counts.update({
            item["predicted_label"]: item["prediction_count"]
            for item in persisted_predictions
            if item["model_name"] == name and item["model_version"] == version
        })
        total_classes = sum(class_counts.values())
        is_active = bool(active and active["model_name"] == name and active["model_version"] == version)
        load_count = stored.get("model_load_count", 0)
        load_failures = stored.get("model_load_failures", 0)
        load_duration_sum = stored.get("model_load_latency_sum_ms", 0.0)
        result.append(
            ModelAggregateResponse(
                model_name=name,
                model_version=version,
                active=is_active,
                development_only=bool(active["development_only"]) if is_active else None,
                model_load_status="historical" if load_count else "unknown",
                model_load_count=load_count,
                model_load_failures=load_failures,
                model_load_duration_ms=(
                    round(load_duration_sum / load_count, 3) if load_count
                    else None
                ),
                prediction_count=prediction_count,
                prediction_errors=prediction_errors,
                prediction_error_rate=round(prediction_errors / max(prediction_count + prediction_errors, 1), 6),
                average_prediction_latency_ms=(
                    round(stored.get("prediction_latency_sum_ms", 0.0) / prediction_count, 3)
                    if prediction_count else None
                ),
                p50_prediction_latency_ms=None,
                p95_prediction_latency_ms=None,
                p99_prediction_latency_ms=None,
                class_counts=class_counts,
                class_proportions={
                    label: round(count / total_classes, 6) if total_classes else 0.0
                    for label, count in class_counts.items()
                },
            )
        )
    return {
        "since_minutes": since_minutes,
        "limit": limit,
        "active_model_name": active["model_name"] if active else None,
        "active_model_version": active["model_version"] if active else None,
        "active_model_scope": "process_local",
        "aggregation_scope": "shared_sqlite_best_effort",
        "storage_status": runtime.storage_status,
        "items": result,
    }


@router.get("/predictions", response_model=PredictionsResponse)
def predictions(
    since_minutes: int = Query(60, ge=1, le=MAX_QUERY_MINUTES),
    limit: int = Query(100, ge=1, le=MAX_QUERY_LIMIT),
    runtime: MonitoringRuntime = Depends(get_monitoring_runtime),
):
    rows = runtime.prediction_aggregates(since_minutes=since_minutes, limit=limit)
    totals: Counter[tuple[str, str]] = Counter()
    for item in rows:
        totals[(item["model_name"], item["model_version"])] += item["prediction_count"]
    items = [
        PredictionAggregateResponse(
            model_name=item["model_name"],
            model_version=item["model_version"],
            predicted_label=item["predicted_label"],
            prediction_count=item["prediction_count"],
            proportion=round(item["prediction_count"] / max(totals[(item["model_name"], item["model_version"])], 1), 6),
        )
        for item in rows
    ]
    timeline = [
        PredictionTimelineResponse(**item)
        for item in runtime.prediction_timeline(since_minutes=since_minutes, limit=limit)
    ]
    return {
        "since_minutes": since_minutes,
        "limit": limit,
        "storage_status": runtime.storage_status,
        "aggregation_scope": "shared_sqlite_best_effort",
        "items": items,
        "timeline": timeline,
    }


@router.get("/errors", response_model=ErrorsResponse)
def errors(
    since_minutes: int = Query(60, ge=1, le=MAX_QUERY_MINUTES),
    limit: int = Query(100, ge=1, le=MAX_QUERY_LIMIT),
    runtime: MonitoringRuntime = Depends(get_monitoring_runtime),
):
    snapshot = runtime.snapshot()
    return {
        "total_request_errors_since_start": snapshot["failed_requests"],
        "error_rate_since_start": snapshot["error_rate"],
        "since_minutes": since_minutes,
        "limit": limit,
        "storage_status": runtime.storage_status,
        "request_counter_scope": "process_local",
        "aggregation_scope": "shared_sqlite_best_effort",
        "items": runtime.error_aggregates(since_minutes=since_minutes, limit=limit),
    }


@router.get("/health", response_model=MonitoringHealthResponse)
def health(
    request: Request,
    runtime: MonitoringRuntime = Depends(get_monitoring_runtime),
):
    snapshot = runtime.snapshot()
    degraded = snapshot["storage_status"] != "available"
    return {
        "status": "degraded" if degraded else "healthy",
        "storage_status": snapshot["storage_status"],
        "storage_available": snapshot["storage_available"],
        "pending_persistence_events": snapshot["pending_persistence_events"],
        "persistence_dropped_events": snapshot["persistence_dropped_events"],
        "model_load_status": snapshot["model_load_status"],
        "classifier_ready": bool(getattr(request.app.state, "classification_ready", False)),
        "counter_scope": "process_local",
    }


@router.get("/rag")
def rag():
    """Expose bounded aggregate RAG metrics; no prompts or document text."""
    return rag_metrics.snapshot()


@router.get("/tickets", response_model=TicketMetricsResponse)
def ticket_metrics(repo: TicketRepository = Depends(get_ticket_repository)):
    """Expose only lane/status/review aggregates through the monitoring auth boundary."""
    return TicketMetricsResponse(**repo.aggregate_metrics())
