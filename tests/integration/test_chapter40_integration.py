import logging
import sqlite3

import pytest
from fastapi.testclient import TestClient

from ai_engine.classification.pii.anonymizer import PIIAnonymizer
from backend.app.api.dependencies import get_classification_service
from backend.app.main import app
from backend.app.services.classification_service import (
    ClassificationService,
    ClassifierMetadata,
    ClassifierOutput,
)


class SyntheticClassifier:
    metadata = ClassifierMetadata(
        model_name="chapter40-synthetic",
        model_version="synthetic-test-v1",
        model_family="TestDouble",
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        artifact_source="development",
        confidence_method="synthetic-test-value",
        confidence_calibrated=False,
        development_only=True,
    )

    def __init__(self, error=None):
        self.error = error
        self.seen = []

    def predict(self, text):
        self.seen.append(text)
        if self.error:
            raise self.error
        return ClassifierOutput("Incident", 0.5)


@pytest.fixture
def chapter40_client(monkeypatch, tmp_path):
    monkeypatch.setenv("ACSS_ENVIRONMENT", "test")
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    monkeypatch.setenv("ACSS_MONITORING_DB", str(tmp_path / "chapter40.sqlite3"))
    monkeypatch.delenv("ACSS_MONITORING_API_KEY", raising=False)
    app.dependency_overrides.clear()
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def _inject(classifier):
    app.dependency_overrides[get_classification_service] = lambda: ClassificationService(
        classifier
    )


def test_development_flow_validates_anonymizes_predicts_and_records_aggregates(
    chapter40_client, tmp_path
):
    raw_marker = "synthetic-pii-marker@example.invalid"
    class AnonymizingTestClassifier(SyntheticClassifier):
        def predict(self, text):
            safe_text = PIIAnonymizer().anonymize_text(text)
            return super().predict(safe_text)

    classifier = AnonymizingTestClassifier()
    _inject(classifier)
    response = chapter40_client.post(
        "/api/v1/ai/classify", json={"text": f"Contact {raw_marker} about a synthetic issue"}
    )

    assert response.status_code == 200
    assert response.json() == {
        "label": "Incident",
        "confidence": 0.5,
        "model_name": "chapter40-synthetic",
        "model_version": "synthetic-test-v1",
    }
    assert raw_marker not in classifier.seen[0]
    assert "[EMAIL]" in classifier.seen[0]
    assert chapter40_client.app.state.monitoring_runtime.flush()
    summary = chapter40_client.get("/api/v1/monitoring/summary").json()
    assert summary["total_requests"] >= 1
    assert summary["successful_requests"] >= 1

    database = tmp_path / "chapter40.sqlite3"
    with sqlite3.connect(database) as connection:
        stored = repr(connection.execute(
            "SELECT * FROM monitoring_minute_aggregates"
        ).fetchall())
    assert raw_marker not in stored


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        ({}, "Invalid classification request"),
        ({"text": ""}, "text must not be empty or whitespace-only"),
        ({"text": " \t"}, "text must not be empty or whitespace-only"),
        ({"text": 123}, "Invalid classification request"),
    ],
)
def test_input_validation_has_stable_json_error(chapter40_client, body, detail):
    response = chapter40_client.post("/api/v1/ai/classify", json=body)
    assert response.status_code == 422
    assert response.json() == {"detail": detail}


def test_oversized_ticket_is_not_echoed_by_pydantic_validation(
    chapter40_client, caplog
):
    marker = "SYNTHETIC-PRIVATE-MARKER"
    caplog.set_level(logging.DEBUG)
    response = chapter40_client.post(
        "/api/v1/ai/classify", json={"text": marker + ("x" * 10_001)}
    )
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid classification request"}
    assert marker not in response.text
    assert marker not in caplog.text


def test_classifier_error_is_generic_and_monitoring_excludes_input(
    chapter40_client, caplog
):
    marker = "synthetic-secret-ticket-marker"
    _inject(SyntheticClassifier(error=RuntimeError(f"failed on {marker}")))
    response = chapter40_client.post(
        "/api/v1/ai/classify", json={"text": marker}
    )
    assert response.status_code == 503
    assert response.json() == {"detail": "Classifier is unavailable"}
    assert marker not in response.text
    assert marker not in caplog.text
    assert chapter40_client.app.state.monitoring_runtime.flush()
    errors = chapter40_client.get("/api/v1/monitoring/errors").json()
    assert errors["items"]
    assert marker not in repr(errors)


def test_monitoring_storage_failure_does_not_break_classification(
    monkeypatch, tmp_path
):
    import backend.app.monitoring.runtime as runtime_module

    class BrokenStore:
        def __init__(self, *args, **kwargs):
            pass

        def initialize(self):
            raise OSError("synthetic storage failure")

        def write_batch(self, events):
            raise OSError("synthetic storage failure")

    monkeypatch.setattr(runtime_module, "SQLiteMonitoringStore", BrokenStore)
    monkeypatch.setenv("ACSS_ENVIRONMENT", "test")
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    monkeypatch.setenv("ACSS_MONITORING_DB", str(tmp_path / "unused.sqlite3"))
    with TestClient(app) as client:
        result = client.post("/api/v1/ai/classify", json={"text": "synthetic"})
        assert result.status_code == 200
        health = client.get("/api/v1/monitoring/health").json()
        assert health["status"] == "degraded"
        assert health["storage_available"] is False


def test_model_loading_failure_keeps_liveness_but_not_readiness(monkeypatch, tmp_path):
    import backend.app.main as main_module

    def fail_to_load(settings):
        raise RuntimeError("synthetic private resolver detail")

    monkeypatch.setattr(main_module, "build_classification_service_from_environment", fail_to_load)
    monkeypatch.setenv("ACSS_ENVIRONMENT", "test")
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    monkeypatch.setenv("ACSS_MONITORING_DB", str(tmp_path / "loading.sqlite3"))
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 503
        assert "synthetic private resolver detail" not in ready.text
        classified = client.post("/api/v1/ai/classify", json={"text": "synthetic"})
        assert classified.status_code == 503
        assert classified.json() == {"detail": "Classifier is not ready"}


def test_missing_mlflow_champion_fails_startup_without_dummy_fallback(
    monkeypatch, tmp_path
):
    from ai_engine.classification.inference import ModelResolutionError
    import backend.app.main as main_module

    calls = []

    def missing_champion(settings):
        calls.append(settings.classifier_mode)
        raise ModelResolutionError("synthetic missing champion")

    monkeypatch.setattr(main_module, "build_classification_service_from_environment", missing_champion)
    monkeypatch.setenv("ACSS_ENVIRONMENT", "test")
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "mlflow")
    monkeypatch.setenv("ACSS_MODEL_NAME", "synthetic-model")
    monkeypatch.setenv("ACSS_MODEL_ALIAS", "champion")
    monkeypatch.delenv("ACSS_MODEL_VERSION", raising=False)
    monkeypatch.setenv("ACSS_MONITORING_DB", str(tmp_path / "missing-champion.sqlite3"))
    with pytest.raises(RuntimeError, match="Configured MLflow classifier could not be loaded"):
        with TestClient(app):
            pass
    assert calls == ["mlflow"]


def test_liveness_readiness_and_monitoring_security(chapter40_client, monkeypatch):
    assert chapter40_client.get("/health/live").json() == {"status": "live"}
    assert chapter40_client.get("/ready").json() == {"status": "ready"}

    assert chapter40_client.get("/health/live").status_code == 200


def test_monitoring_key_is_required_when_configured(monkeypatch, tmp_path):
    key = "chapter40-synthetic-monitoring-key-123"
    monkeypatch.setenv("ACSS_ENVIRONMENT", "test")
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    monkeypatch.setenv("ACSS_MONITORING_DB", str(tmp_path / "authenticated.sqlite3"))
    monkeypatch.setenv("ACSS_MONITORING_API_KEY", key)
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/ready").status_code == 200
        assert client.get("/api/v1/monitoring/summary").status_code == 401
        response = client.get(
            "/api/v1/monitoring/summary",
            headers={"X-ACSS-Monitoring-Key": key},
        )
        assert response.status_code == 200
        assert key not in response.text


def test_openapi_and_configured_cors_are_frontend_ready(monkeypatch, tmp_path):
    from backend.app.config import ACSSSettings
    from backend.app.main import create_app

    monkeypatch.setenv("ACSS_ENVIRONMENT", "test")
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    monkeypatch.setenv("ACSS_MONITORING_DB", str(tmp_path / "cors.sqlite3"))
    settings = ACSSSettings.from_environment(
        {"ACSS_CORS_ALLOWED_ORIGINS": "https://ui.example.test"}
    )
    configured_app = create_app(settings)
    with TestClient(configured_app) as client:
        spec = client.get("/openapi.json").json()
        assert {
            "/health",
            "/health/live",
            "/ready",
            "/health/ready",
            "/api/v1/monitoring/summary",
            "/api/v1/monitoring/health",
        } <= set(spec["paths"])
        operation = spec["paths"]["/api/v1/ai/classify"]["post"]
        assert operation["requestBody"]["content"]["application/json"]
        assert operation["responses"]["200"]["content"]["application/json"]
        assert {"422", "502", "503"} <= set(operation["responses"])
        error_schema = spec["components"]["schemas"]["ClassificationErrorResponse"]
        assert set(error_schema["properties"]) == {"detail"}
        cors = client.options(
            "/api/v1/ai/classify",
            headers={
                "Origin": "https://ui.example.test",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type,authorization",
            },
        )
        assert cors.status_code == 200
        assert cors.headers["access-control-allow-origin"] == "https://ui.example.test"
        assert "access-control-allow-credentials" not in cors.headers
