"""HTTP-level hardening checks for the classification endpoint."""

from __future__ import annotations

from dataclasses import replace

from fastapi.testclient import TestClient

from backend.app.api.dependencies import SyntheticClassifier
from backend.app.config import ACSSSettings
from backend.app.main import create_app
from backend.app.monitoring.metrics import MetricsCollector
from backend.app.monitoring.runtime import MonitoringRuntime
from backend.app.services.classification_service import (
    ClassificationService,
    ClassifierMetadata,
    ClassifierOutput,
)


class _FakeStore:
    def initialize(self) -> None:
        return None

    def write_batch(self, events) -> None:
        return None

    def request_aggregates(self, *, since_minutes, limit):
        return []

    def model_aggregates(self, *, since_minutes, limit):
        return []

    def prediction_aggregates(self, *, since_minutes, limit):
        return []

    def prediction_timeline(self, *, since_minutes, limit):
        return []

    def error_aggregates(self, *, since_minutes, limit):
        return []


class _BadClassifier:
    metadata = ClassifierMetadata(
        model_name="synthetic-bad",
        model_version="1",
        model_family="Synthetic",
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        artifact_source="development",
        confidence_method="test_probability",
        confidence_calibrated=False,
        development_only=True,
    )

    def predict(self, text: str) -> ClassifierOutput:
        return ClassifierOutput("Unknown", 0.9)


def _app(classifier=None):
    settings = replace(ACSSSettings.from_environment(), classifier_mode="development")
    app = create_app(settings)
    app.state.settings = settings
    app.state.classification_service = ClassificationService(
        classifier if classifier is not None else SyntheticClassifier()
    )
    collector = MetricsCollector()
    runtime = MonitoringRuntime(collector=collector, store=_FakeStore(), settings=settings)
    app.state.monitoring_runtime = runtime
    return app, collector


def test_valid_inference_records_aggregate_confidence() -> None:
    app, collector = _app()
    client = TestClient(app)

    response = client.post(
        "/api/v1/ai/classify", json={"text": "synthetic customer message"}
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["model_name"] == "acss-synthetic-dummy"
    assert payload["model_version"] == "0.0.0-dummy"
    summary = collector.snapshot()
    assert summary["confidence_histogram"]["0.5-0.75"] == 1
    assert summary["total_requests"] >= 1


def test_oversized_payload_is_rejected_before_parsing() -> None:
    app, _ = _app()
    client = TestClient(app)

    response = client.post(
        "/api/v1/ai/classify",
        json={"text": "short"},
        headers={"Content-Length": "999999"},
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "Request payload is too large"


def test_control_characters_are_rejected_without_echoing_input() -> None:
    app, _ = _app()
    client = TestClient(app)
    marker = "SYNTHETIC_PRIVATE_TEXT"

    response = client.post(
        "/api/v1/ai/classify", json={"text": marker + "\x00"}
    )

    assert response.status_code == 422
    assert marker not in response.text


def test_invalid_prediction_response_is_rejected() -> None:
    app, _ = _app(_BadClassifier())
    client = TestClient(app)

    response = client.post("/api/v1/ai/classify", json={"text": "synthetic"})

    assert response.status_code == 502
    assert "invalid response" in response.json()["detail"]


def test_no_raw_text_in_logs_or_monitoring(caplog) -> None:
    marker = "HIGHLY_SENSITIVE_SYNTHETIC_TEXT"
    app, collector = _app()
    client = TestClient(app)

    with caplog.at_level("DEBUG"):
        client.post("/api/v1/ai/classify", json={"text": marker})

    assert marker not in caplog.text
    assert marker not in str(collector.snapshot())
