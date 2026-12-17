import math

import pytest
from fastapi.testclient import TestClient

from backend.app.api.dependencies import get_classification_service
from backend.app.main import app
from backend.app.services.classification_service import (
    ClassificationService,
    ClassifierMetadata,
    ClassifierOutput,
)


class ControlledClassifier:
    """Local fake classifier for API integration tests; it never loads a model."""

    metadata = ClassifierMetadata(
        model_name="integration-test-synthetic",
        model_version="test-1",
        model_family="TestDouble",
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        artifact_source="development",
        confidence_method="test_probability",
        confidence_calibrated=False,
        development_only=True,
    )

    def __init__(self, output=None, *, error=None):
        self.output = output if output is not None else ClassifierOutput("Request", 0.875)
        self.error = error
        self.received_texts = []

    def predict(self, text: str) -> ClassifierOutput:
        self.received_texts.append(text)
        if self.error is not None:
            raise self.error
        return self.output


@pytest.fixture
def http_client(monkeypatch):
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    app.dependency_overrides.clear()
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def inject_classifier(classifier: ControlledClassifier) -> None:
    app.dependency_overrides[get_classification_service] = lambda: ClassificationService(
        classifier
    )


def test_classify_http_success_uses_injected_classifier_and_response_schema(http_client):
    classifier = ControlledClassifier()
    inject_classifier(classifier)

    response = http_client.post(
        "/api/v1/ai/classify", json={"text": "synthetic HTTP test input"}
    )

    assert response.status_code == 200
    assert response.json() == {
        "label": "Request",
        "confidence": 0.875,
        "model_name": "integration-test-synthetic",
        "model_version": "test-1",
    }
    assert classifier.received_texts == ["synthetic HTTP test input"]


@pytest.mark.parametrize(
    ("body", "expected_status"),
    [
        (None, 422),
        ({}, 422),
        ({"text": ""}, 422),
        ({"text": "  \t"}, 422),
        ({"text": 12}, 422),
        ({"text": "valid", "unexpected": True}, 422),
    ],
)
def test_classify_http_rejects_empty_or_invalid_body(http_client, body, expected_status):
    response = http_client.post("/api/v1/ai/classify", json=body)
    assert response.status_code == expected_status
    assert response.headers["content-type"].startswith("application/json")


def test_classify_http_maps_classifier_unavailable_without_leaking_input(http_client):
    private_marker = "synthetic-private-marker"
    inject_classifier(
        ControlledClassifier(error=RuntimeError(f"failure for {private_marker}"))
    )

    response = http_client.post(
        "/api/v1/ai/classify", json={"text": private_marker}
    )

    assert response.status_code == 503
    assert response.json() == {"detail": "Classifier is unavailable"}
    assert private_marker not in response.text


def test_classify_http_rejects_invalid_label(http_client):
    inject_classifier(ControlledClassifier(ClassifierOutput("Other", 0.5)))

    response = http_client.post("/api/v1/ai/classify", json={"text": "synthetic"})

    assert response.status_code == 502
    assert response.json() == {"detail": "Classifier returned an invalid response"}


@pytest.mark.parametrize("confidence", [-0.1, 1.1, math.nan, math.inf, True, "0.9"])
def test_classify_http_rejects_invalid_confidence(http_client, confidence):
    inject_classifier(ControlledClassifier(ClassifierOutput("Request", confidence)))

    response = http_client.post("/api/v1/ai/classify", json={"text": "synthetic"})

    assert response.status_code == 502
    assert response.json() == {"detail": "Classifier returned an invalid response"}


def test_default_endpoint_identifies_placeholder_not_validated_model(http_client):
    response = http_client.post(
        "/api/v1/ai/classify", json={"text": "synthetic placeholder check"}
    )

    assert response.status_code == 200
    assert response.json() == {
        "label": "Incident",
        "confidence": 0.5,
        "model_name": "acss-synthetic-dummy",
        "model_version": "0.0.0-dummy",
    }
