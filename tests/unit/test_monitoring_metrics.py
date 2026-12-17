from backend.app.monitoring.metrics import MetricsCollector
from backend.app.services.classification_service import ClassifierMetadata


def _metadata(name="test-model", version="7"):
    return ClassifierMetadata(
        model_name=name,
        model_version=version,
        model_family="TestDouble",
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        artifact_source="development",
        confidence_method="test-only",
        confidence_calibrated=False,
        development_only=True,
    )


def test_empty_collector_has_zero_counts_and_no_latency_percentiles():
    metrics = MetricsCollector()
    snapshot = metrics.snapshot()
    assert snapshot["total_requests"] == 0
    assert snapshot["failed_requests"] == 0
    assert snapshot["average_latency_ms"] is None
    assert snapshot["p50_latency_ms"] is None
    assert snapshot["p95_latency_ms"] is None
    assert snapshot["p99_latency_ms"] is None
    assert snapshot["uptime_seconds"] >= 0


def test_request_counts_status_error_rate_and_nearest_rank_percentiles():
    now = [1_000.0]
    metrics = MetricsCollector(latency_window_seconds=30, max_observations=10, clock=lambda: now[0])
    for code, latency in ((200, 10), (201, 20), (503, 30), (422, 40)):
        metrics.record_request(
            method="POST", endpoint="/api/v1/ai/classify", status_code=code,
            duration_ms=latency,
        )
    snapshot = metrics.snapshot()
    assert snapshot["total_requests"] == 4
    assert snapshot["successful_requests"] == 2
    assert snapshot["failed_requests"] == 2
    assert snapshot["error_rate"] == 0.5
    assert snapshot["requests_by_status"] == {"200": 1, "201": 1, "503": 1, "422": 1}
    assert snapshot["average_latency_ms"] == 25
    assert snapshot["p50_latency_ms"] == 20
    assert snapshot["p95_latency_ms"] == 40
    assert snapshot["p99_latency_ms"] == 40


def test_latency_window_and_sample_capacity_are_bounded():
    now = [100.0]
    metrics = MetricsCollector(latency_window_seconds=5, max_observations=3, clock=lambda: now[0])
    for index in range(5):
        metrics.record_request(
            method="GET", endpoint="/health", status_code=200,
            duration_ms=index + 1, timestamp=100 + index,
        )
    now[0] = 104.0
    snapshot = metrics.snapshot()
    assert snapshot["total_requests"] == 5
    assert snapshot["latency_observations"] == 3
    assert snapshot["average_latency_ms"] == 4
    assert snapshot["p50_latency_ms"] == 4


def test_model_metrics_use_loaded_identity_and_only_allowed_prediction_labels():
    metrics = MetricsCollector(clock=lambda: 1_000.0)
    model = _metadata("actually-loaded-model", "3")
    metrics.record_model_load(model, duration_ms=125.5, success=True)
    metrics.record_request(
        method="POST", endpoint="/api/v1/ai/classify", status_code=200,
        duration_ms=140, model_name=model.model_name, model_version=model.model_version,
        predicted_label="Incident", prediction_latency_ms=12.5,
    )
    metrics.record_request(
        method="POST", endpoint="/api/v1/ai/classify", status_code=503,
        duration_ms=30, model_name=model.model_name, model_version=model.model_version,
        error_type="PREDICTION_EXECUTION_ERROR", prediction_latency_ms=10,
    )
    # Uncontrolled labels and high-cardinality path values never enter statistics.
    metrics.record_request(
        method="POST", endpoint="/items/user-private-identifier-1234567890", status_code=400,
        duration_ms=1, model_name="actually-loaded-model", model_version="3",
        predicted_label="private-user-value",
    )
    snapshot = metrics.snapshot()
    assert snapshot["active_model"]["model_version"] == "3"
    assert snapshot["model_load_status"] == "ready"
    assert snapshot["model_load_duration_ms"] == 125.5
    row = next(item for item in snapshot["models"] if item["model_name"] == "actually-loaded-model")
    assert row["prediction_count"] == 1
    assert row["prediction_errors"] == 1
    assert row["class_counts"]["Incident"] == 1
    assert row["class_counts"]["Change"] == 0
    assert "private-user-value" not in repr(snapshot)
    assert "/items/user-private-identifier-1234567890" not in repr(snapshot)
    assert "/other" in repr(snapshot)


def test_model_version_cardinality_is_capped():
    metrics = MetricsCollector()
    for index in range(40):
        metrics.record_request(
            method="POST", endpoint="/api/v1/ai/classify", status_code=200,
            duration_ms=1, model_name="classifier", model_version=str(index + 1),
            predicted_label="Request",
        )
    assert len(metrics.snapshot()["models"]) <= 32


def test_storage_drop_and_error_counters_are_visible():
    metrics = MetricsCollector()
    metrics.record_storage_drop()
    metrics.record_storage_error()
    snapshot = metrics.snapshot()
    assert snapshot["persistence_dropped_events"] == 1
    assert snapshot["storage_errors"] == 1


def test_failed_registry_model_resolution_has_a_safe_error_category():
    metrics = MetricsCollector()
    event = metrics.record_model_load(
        None,
        duration_ms=12,
        success=False,
        error_type="MODEL_RESOLUTION_ERROR",
    )
    assert event["error_type"] == "MODEL_RESOLUTION_ERROR"
    assert metrics.snapshot()["errors_by_type"] == {"MODEL_RESOLUTION_ERROR": 1}
