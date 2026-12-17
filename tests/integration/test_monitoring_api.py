import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend.app.api.dependencies import (
    get_classification_service,
    validate_monitoring_auth_configuration,
)
from backend.app.main import app
from backend.app.services.classification_service import (
    ClassificationService,
    ClassifierMetadata,
    ClassifierOutput,
)


class MonitoringTestClassifier:
    metadata = ClassifierMetadata(
        model_name="monitoring-test-model",
        model_version="test-1",
        model_family="TestDouble",
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        artifact_source="development",
        confidence_method="synthetic-test-value",
        confidence_calibrated=False,
        development_only=True,
    )

    def predict(self, text: str) -> ClassifierOutput:
        del text
        return ClassifierOutput("Incident", 0.5)


def test_monitoring_endpoints_return_aggregates_and_never_persist_request_payload(
    monkeypatch, tmp_path
):
    database = tmp_path / "observability.sqlite3"
    monkeypatch.setenv("ACSS_MONITORING_DB", str(database))
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    monkeypatch.setenv("ACSS_ENVIRONMENT", "development")
    monkeypatch.delenv("ACSS_MONITORING_API_KEY", raising=False)
    private_marker = "synthetic-private-ticket-marker"
    app.dependency_overrides.clear()
    app.dependency_overrides[get_classification_service] = lambda: ClassificationService(
        MonitoringTestClassifier()
    )
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/v1/ai/classify", json={"text": private_marker}
            )
            assert response.status_code == 200
            assert response.json()["model_version"] == "test-1"

            endpoints = (
                "/api/v1/monitoring/summary",
                "/api/v1/monitoring/requests",
                "/api/v1/monitoring/latency",
                "/api/v1/monitoring/models",
                "/api/v1/monitoring/predictions",
                "/api/v1/monitoring/errors",
                "/api/v1/monitoring/health",
            )
            responses = [client.get(path) for path in endpoints]
            assert all(item.status_code == 200 for item in responses)
            assert all(item.headers["content-type"].startswith("application/json") for item in responses)

            summary = responses[0].json()
            assert summary["counter_scope"] == "process_local"
            assert summary["total_requests"] >= 1
            assert summary["requests_by_status"].get("200", 0) >= 1
            assert private_marker not in repr([item.json() for item in responses])
            assert responses[6].json()["classifier_ready"] is True
    finally:
        app.dependency_overrides.clear()

    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT * FROM monitoring_minute_aggregates"
        ).fetchall()
        columns = [
            item[1]
            for item in connection.execute(
                "PRAGMA table_info(monitoring_minute_aggregates)"
            )
        ]
    serialized_rows = repr((columns, rows))
    assert rows
    assert private_marker not in serialized_rows
    assert not {"body", "request_text", "headers", "response_body"}.intersection(columns)


def test_monitoring_api_key_protects_monitoring_but_not_public_liveness(
    monkeypatch, tmp_path, caplog
):
    monkeypatch.setenv("ACSS_MONITORING_DB", str(tmp_path / "auth.sqlite3"))
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    monkeypatch.setenv("ACSS_ENVIRONMENT", "development")
    secret = "synthetic-monitoring-key-with-enough-entropy-123"
    monkeypatch.setenv("ACSS_MONITORING_API_KEY", secret)
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        missing = client.get("/api/v1/monitoring/summary")
        wrong = client.get(
            "/api/v1/monitoring/summary",
            headers={"X-ACSS-Monitoring-Key": "wrong-synthetic-key"},
        )
        correct = client.get(
            "/api/v1/monitoring/summary",
            headers={"X-ACSS-Monitoring-Key": secret},
        )
    assert missing.status_code == wrong.status_code == 401
    assert correct.status_code == 200
    assert secret not in missing.text + wrong.text + caplog.text


def test_repeated_prediction_failures_are_counted_without_payloads(monkeypatch, tmp_path):
    database = tmp_path / "prediction-errors.sqlite3"
    monkeypatch.setenv("ACSS_MONITORING_DB", str(database))
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    monkeypatch.setenv("ACSS_ENVIRONMENT", "development")
    monkeypatch.delenv("ACSS_MONITORING_API_KEY", raising=False)

    class BrokenClassifier(MonitoringTestClassifier):
        def predict(self, text: str) -> ClassifierOutput:
            del text
            raise RuntimeError("synthetic classifier failure")

    app.dependency_overrides.clear()
    app.dependency_overrides[get_classification_service] = lambda: ClassificationService(
        BrokenClassifier()
    )
    try:
        with TestClient(app) as client:
            for _ in range(4):
                response = client.post(
                    "/api/v1/ai/classify", json={"text": "synthetic private input"}
                )
                assert response.status_code == 503
            summary = client.get("/api/v1/monitoring/summary").json()
            assert summary["errors_by_type"]["PREDICTION_EXECUTION_ERROR"] == 4
            assert summary["counter_scope"] == "process_local"
    finally:
        app.dependency_overrides.clear()


def test_production_requires_explicit_mlflow_classifier_and_monitoring_key(monkeypatch):
    monkeypatch.setenv("ACSS_ENVIRONMENT", "production")
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    monkeypatch.delenv("ACSS_MONITORING_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="Production requires"):
        validate_monitoring_auth_configuration()

    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "mlflow")
    with pytest.raises(RuntimeError, match="requires a configured API key"):
        validate_monitoring_auth_configuration()

    monkeypatch.setenv(
        "ACSS_MONITORING_API_KEY", "synthetic-monitoring-key-with-enough-entropy-123"
    )
    monkeypatch.setenv("ACSS_MODEL_NAME", "synthetic-auth-test-model")
    monkeypatch.setenv("ACSS_MODEL_ALIAS", "champion")
    validate_monitoring_auth_configuration()

    monkeypatch.delenv("ACSS_ENVIRONMENT", raising=False)
    monkeypatch.delenv("ACSS_MONITORING_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="requires a configured API key"):
        validate_monitoring_auth_configuration()
