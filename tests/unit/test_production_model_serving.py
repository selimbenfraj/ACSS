from fastapi.testclient import TestClient
from fastapi import HTTPException

from backend.app.main import app, readiness
from backend.app.services.classification_service import (
    ClassificationService,
    ClassifierMetadata,
    ClassifierOutput,
)


class LoadedModelDouble:
    metadata = ClassifierMetadata(
        model_name="approved-model-test-double",
        model_version="5",
        model_family="SyntheticTestDouble",
        dataset_provenance="approved-internal-test-fixture",
        dataset_version="fixture-v1",
        artifact_source="mlflow",
        confidence_method="predict_proba:max_class_probability",
        confidence_calibrated=True,
        development_only=False,
        source_run_id="fixture-run",
        anonymizer_version="1.0.0",
        calibration_reference="fixture-only",
    )

    def __init__(self):
        self.calls = []
        self.error = None

    def predict(self, text):
        self.calls.append(text)
        if self.error is not None:
            raise self.error
        return ClassifierOutput("Request", 0.875)


def test_readiness_is_false_before_model_load(monkeypatch):
    monkeypatch.setattr(app.state, "classification_ready", False, raising=False)
    try:
        readiness()
    except HTTPException as exc:
        assert exc.status_code == 503
        assert exc.detail == "Classifier is not ready"
    else:
        raise AssertionError("Readiness unexpectedly passed before model load")


def test_mlflow_mode_fails_startup_without_a_trusted_model(monkeypatch):
    marker = "private-registry-detail"

    def fail_load():
        raise RuntimeError(marker)

    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "mlflow")
    monkeypatch.setenv("ACSS_ENVIRONMENT", "development")
    monkeypatch.setenv("ACSS_MODEL_NAME", "approved-model-test-double")
    monkeypatch.setenv("ACSS_MODEL_ALIAS", "champion")
    monkeypatch.setattr("backend.app.main.build_classification_service_from_environment", fail_load)

    try:
        with TestClient(app):
            raise AssertionError("MLflow mode unexpectedly started without a model")
    except RuntimeError as exc:
        assert str(exc) == "Configured MLflow classifier could not be loaded"
        assert marker not in str(exc)


def test_loaded_classifier_is_reused_and_health_endpoints_are_safe(monkeypatch, caplog):
    classifier = LoadedModelDouble()
    service = ClassificationService(classifier)
    loads = []

    def load_once(_settings=None):
        loads.append(1)
        return service

    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "mlflow")
    monkeypatch.setenv("ACSS_ENVIRONMENT", "development")
    monkeypatch.setenv("ACSS_MODEL_NAME", "approved-model-test-double")
    monkeypatch.setenv("ACSS_MODEL_ALIAS", "champion")
    monkeypatch.setattr("backend.app.main.build_classification_service_from_environment", load_once)
    secret_text = "SYNTHETIC_PRIVATE_TICKET_MARKER"

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "live"}
        assert client.get("/health/live").json() == {"status": "live"}
        assert client.get("/ready").json() == {"status": "ready"}
        assert client.get("/health/ready").json() == {"status": "ready"}
        first = client.post("/api/v1/ai/classify", json={"text": secret_text})
        second = client.post("/api/v1/ai/classify", json={"text": "another synthetic input"})

    assert first.status_code == second.status_code == 200
    assert first.json() == {
        "label": "Request",
        "confidence": 0.875,
        "model_name": "approved-model-test-double",
        "model_version": "5",
    }
    assert loads == [1]
    assert classifier.calls == [secret_text, "another synthetic input"]
    assert secret_text not in caplog.text


def test_inference_failure_does_not_log_ticket_or_model_exception(monkeypatch, caplog):
    classifier = LoadedModelDouble()
    marker = "SYNTHETIC_PRIVATE_ERROR_MARKER"
    classifier.error = RuntimeError(marker)
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "mlflow")
    monkeypatch.setenv("ACSS_ENVIRONMENT", "development")
    monkeypatch.setenv("ACSS_MODEL_NAME", "approved-model-test-double")
    monkeypatch.setenv("ACSS_MODEL_ALIAS", "champion")
    monkeypatch.setattr(
        "backend.app.main.build_classification_service_from_environment",
        lambda _settings=None: ClassificationService(classifier),
    )

    with TestClient(app) as client:
        response = client.post("/api/v1/ai/classify", json={"text": marker})

    assert response.status_code == 503
    assert marker not in response.text
    assert marker not in caplog.text
