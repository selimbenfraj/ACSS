"""Aggregated monitoring responses; no request or ticket fields are modeled."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class MonitoringResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelSnapshotResponse(MonitoringResponse):
    model_name: str
    model_version: str
    prediction_count: int
    prediction_errors: int
    error_rate: float
    class_counts: dict[str, int]
    class_proportions: dict[str, float]
    average_prediction_latency_ms: float | None
    p50_prediction_latency_ms: float | None
    p95_prediction_latency_ms: float | None
    p99_prediction_latency_ms: float | None


class MonitoringSummaryResponse(MonitoringResponse):
    counter_scope: str
    started_at: str
    uptime_seconds: float
    total_requests: int
    successful_requests: int
    failed_requests: int
    error_rate: float
    requests_by_status: dict[str, int]
    errors_by_type: dict[str, int]
    errors_by_endpoint: dict[str, int]
    average_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    p99_latency_ms: float | None
    latency_window_seconds: int
    latency_observations: int
    model_load_status: str
    model_loads_total: int
    model_load_failures: int
    model_load_duration_ms: float | None
    active_model: dict[str, str | bool] | None
    storage_available: bool
    storage_status: str
    persistence_dropped_events: int
    storage_errors: int
    pending_persistence_events: int
    confidence_histogram: dict[str, int] = {}
    models: list[ModelSnapshotResponse]


class RequestAggregateResponse(MonitoringResponse):
    endpoint: str
    method: str
    status_code: int
    latest_bucket: str
    total_requests: int
    successful_requests: int
    failed_requests: int
    total_latency_ms: float
    latency_observations: int


class RequestsResponse(MonitoringResponse):
    since_minutes: int
    limit: int
    storage_status: str
    aggregation_scope: str
    items: list[RequestAggregateResponse]


class LatencyResponse(MonitoringResponse):
    counter_scope: str
    historical_aggregation_scope: str
    window_seconds: int
    observations: int
    average_latency_ms: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    p99_latency_ms: float | None
    historical_request_aggregates: list[RequestAggregateResponse]
    storage_status: str


class ModelAggregateResponse(MonitoringResponse):
    model_name: str
    model_version: str
    active: bool
    development_only: bool | None
    model_load_status: str
    model_load_count: int
    model_load_failures: int
    model_load_duration_ms: float | None
    prediction_count: int
    prediction_errors: int
    prediction_error_rate: float
    average_prediction_latency_ms: float | None
    p50_prediction_latency_ms: float | None
    p95_prediction_latency_ms: float | None
    p99_prediction_latency_ms: float | None
    class_counts: dict[str, int]
    class_proportions: dict[str, float]


class ModelsResponse(MonitoringResponse):
    since_minutes: int
    limit: int
    active_model_name: str | None
    active_model_version: str | None
    active_model_scope: str
    aggregation_scope: str
    storage_status: str
    items: list[ModelAggregateResponse]


class PredictionAggregateResponse(MonitoringResponse):
    model_name: str
    model_version: str
    predicted_label: str
    prediction_count: int
    proportion: float


class PredictionTimelineResponse(MonitoringResponse):
    bucket_minute: str
    model_name: str
    model_version: str
    prediction_count: int


class PredictionsResponse(MonitoringResponse):
    since_minutes: int
    limit: int
    storage_status: str
    aggregation_scope: str
    items: list[PredictionAggregateResponse]
    timeline: list[PredictionTimelineResponse]


class ErrorAggregateResponse(MonitoringResponse):
    endpoint: str
    error_type: str
    status_code: int
    latest_bucket: str
    error_count: int


class ErrorsResponse(MonitoringResponse):
    total_request_errors_since_start: int
    error_rate_since_start: float
    since_minutes: int
    limit: int
    storage_status: str
    request_counter_scope: str
    aggregation_scope: str
    items: list[ErrorAggregateResponse]


class MonitoringHealthResponse(MonitoringResponse):
    status: str
    storage_status: str
    storage_available: bool
    pending_persistence_events: int
    persistence_dropped_events: int
    model_load_status: str
    classifier_ready: bool
    counter_scope: str
