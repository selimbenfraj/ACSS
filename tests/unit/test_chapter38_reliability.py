from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from backend.app.monitoring.runtime import MonitoringRuntime
from backend.app.monitoring.storage import SQLiteMonitoringStore
from backend.app.main import app
from backend.app.services.classification_service import (
    ClassificationService,
    ClassifierExecutionError,
    ClassifierMetadata,
    ClassifierOutput,
)


class ConcurrentClassifier:
    metadata = ClassifierMetadata(
        model_name="concurrency-test-model",
        model_version="synthetic-1",
        model_family="TestDouble",
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        artifact_source="development",
        confidence_method="synthetic-test-value",
        confidence_calibrated=False,
        development_only=True,
    )

    def predict(self, text: str) -> ClassifierOutput:
        return ClassifierOutput("Request" if text else "Incident", 0.5)


def test_classification_service_handles_concurrent_predictions_without_shared_mutation():
    service = ClassificationService(ConcurrentClassifier())
    inputs = [f"synthetic-{index}" for index in range(100)]
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(service.classify, inputs))
    assert len(results) == 100
    assert all(result.label == "Request" for result in results)
    assert {result.model_version for result in results} == {"synthetic-1"}


def test_classifier_exception_is_isolated_and_later_prediction_still_works():
    class FlakyClassifier(ConcurrentClassifier):
        def __init__(self):
            self.fail = True

        def predict(self, text: str) -> ClassifierOutput:
            if self.fail:
                self.fail = False
                raise RuntimeError("synthetic internal failure")
            return super().predict(text)

    service = ClassificationService(FlakyClassifier())
    with pytest.raises(ClassifierExecutionError):
        service.classify("synthetic failing input")
    assert service.classify("synthetic succeeding input").label == "Request"


def test_invalid_monitoring_path_fails_open_without_using_mlflow_store(monkeypatch):
    monkeypatch.setenv("ACSS_MONITORING_DB", ".mlflow/mlflow.db")
    runtime = MonitoringRuntime()
    runtime.start()
    runtime.record_request(
        method="GET", endpoint="/health", status_code=200, duration_ms=1
    )
    assert runtime.snapshot()["total_requests"] == 1
    assert runtime.snapshot()["storage_status"] == "degraded"
    assert runtime.stop(timeout_seconds=2) is False


@pytest.mark.parametrize("capacity", [0, -1, True, 100_001, 1.5])
def test_runtime_refuses_unbounded_or_invalid_queue_capacity(capacity):
    with pytest.raises(ValueError, match="queue_capacity"):
        MonitoringRuntime(queue_capacity=capacity)


def test_monitoring_storage_recovers_for_new_events_after_temporary_failure(tmp_path):
    class RecoverableStore:
        def __init__(self, path):
            self.inner = SQLiteMonitoringStore(path)
            self.fail = True

        def initialize(self):
            if self.fail:
                raise OSError("synthetic unavailable")
            self.inner.initialize()

        def write_batch(self, events):
            if self.fail:
                raise OSError("synthetic unavailable")
            self.inner.write_batch(events)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    store = RecoverableStore(tmp_path / "recoverable.sqlite3")
    runtime = MonitoringRuntime(store=store)
    runtime.start()
    runtime.record_request(
        method="GET", endpoint="/health", status_code=200, duration_ms=1
    )
    assert runtime.flush(timeout_seconds=2)
    store.fail = False
    runtime.record_request(
        method="GET", endpoint="/health", status_code=200, duration_ms=2
    )
    assert runtime.flush(timeout_seconds=5)
    assert runtime.snapshot()["storage_available"] is True
    assert runtime.snapshot()["storage_status"] == "degraded"
    persisted = store.inner.request_aggregates(since_minutes=60, limit=10)
    assert sum(item["total_requests"] for item in persisted) == 1
    assert runtime.stop(timeout_seconds=5) is False


def test_development_model_startup_failure_keeps_liveness_but_not_readiness(monkeypatch):
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    monkeypatch.setenv("ACSS_ENVIRONMENT", "test")
    monkeypatch.delenv("ACSS_MONITORING_API_KEY", raising=False)

    def fail_load():
        raise RuntimeError("synthetic loader failure")

    monkeypatch.setattr(
        "backend.app.main.build_classification_service_from_environment", fail_load
    )
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/ready").status_code == 503
        classify = client.post(
            "/api/v1/ai/classify", json={"text": "synthetic readiness probe"}
        )
        assert classify.status_code == 503
        assert classify.json() == {"detail": "Classifier is not ready"}
