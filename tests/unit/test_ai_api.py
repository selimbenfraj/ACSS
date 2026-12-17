import math

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from backend.app.api.dependencies import get_classification_service
from backend.app.api.dependencies import SyntheticClassifier
from backend.app.api.v1.ai import classify, router as ai_router
from backend.app.main import app
from backend.app.schemas.ai import ClassificationRequest, ClassificationResponse
from backend.app.services.classification_service import (
    ClassificationInputError,
    ClassificationService,
    ClassifierMetadata,
    ClassifierExecutionError,
    ClassifierOutput,
    InvalidClassifierOutput,
)


class StubClassifier:
    metadata = ClassifierMetadata(
        model_name="synthetic-test-classifier",
        model_version="test-1",
        model_family="TestDouble",
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        artifact_source="development",
        confidence_method="test_probability",
        confidence_calibrated=False,
        development_only=True,
    )

    def __init__(self, output=None, error=None):
        self.output = output if output is not None else ClassifierOutput("Request", 0.875)
        self.error = error
        self.received = []

    def predict(self, text):
        self.received.append(text)
        if self.error:
            raise self.error
        return self.output


def _call(classifier, text):
    return classify(
        ClassificationRequest(text=text),
        service=ClassificationService(classifier),
    )


def test_classify_success_and_injected_synthetic_classifier():
    classifier = StubClassifier()
    response = _call(classifier, "synthetic request text")

    assert isinstance(response, ClassificationResponse)
    assert response.model_dump() == {
        "label": "Request",
        "confidence": 0.875,
        "model_name": "synthetic-test-classifier",
        "model_version": "test-1",
    }
    assert classifier.received == ["synthetic request text"]


def test_default_dependency_is_explicitly_synthetic_dummy():
    response = ClassificationService(SyntheticClassifier()).classify("any development text")
    assert response.model_name == "acss-synthetic-dummy"
    assert response.model_version == "0.0.0-dummy"
    assert response.label == "Incident"
    assert response.confidence == 0.5
    assert response.model_metadata.development_only is True
    assert response.model_metadata.confidence_method == "development_constant"
    assert response.model_metadata.confidence_calibrated is False


@pytest.mark.parametrize("text", ["", "  \n"])
def test_empty_text_is_rejected(text):
    with pytest.raises(HTTPException) as error:
        _call(StubClassifier(), text)
    assert error.value.status_code == 422
    assert "empty or whitespace-only" in error.value.detail


@pytest.mark.parametrize("payload", [{}, {"text": 42}, {"text": "ok", "extra": "no"}])
def test_invalid_request_schema_is_rejected(payload):
    with pytest.raises(ValidationError):
        ClassificationRequest.model_validate(payload)


def test_oversized_request_is_rejected_by_schema():
    with pytest.raises(ValidationError):
        ClassificationRequest.model_validate({"text": "x" * 10_001})


def test_classifier_error_is_generic_and_does_not_leak_input():
    marker = "SYNTHETIC_PRIVATE_MARKER"
    with pytest.raises(HTTPException) as error:
        _call(StubClassifier(error=RuntimeError(f"failed on {marker}")), marker)
    assert error.value.status_code == 503
    assert marker not in error.value.detail


def test_invalid_label_is_rejected():
    with pytest.raises(HTTPException) as error:
        _call(StubClassifier(output=ClassifierOutput("Unknown", 0.5)), "synthetic")
    assert error.value.status_code == 502
    assert "invalid response" in error.value.detail


@pytest.mark.parametrize("confidence", [-0.1, 1.1, math.nan, math.inf, True, "high"])
def test_invalid_confidence_is_rejected(confidence):
    with pytest.raises(HTTPException) as error:
        _call(StubClassifier(output=ClassifierOutput("Request", confidence)), "synthetic")
    assert error.value.status_code == 502


def test_service_input_and_classifier_failures_are_distinct():
    classifier = StubClassifier()
    service = ClassificationService(classifier)
    with pytest.raises(ClassificationInputError):
        service.classify("\t ")
    with pytest.raises(ClassifierExecutionError):
        ClassificationService(StubClassifier(error=RuntimeError("private"))).classify("valid")


def test_service_rejects_non_finite_or_invalid_confidence():
    for value in (math.nan, math.inf, -0.01, 1.01, True):
        with pytest.raises(InvalidClassifierOutput):
            ClassificationService(
                StubClassifier(output=ClassifierOutput("Request", value))
            ).classify("synthetic")


def test_api_route_is_registered_with_expected_path_and_response_schema():
    operation = app.openapi()["paths"]["/api/v1/ai/classify"]["post"]
    assert operation["operationId"] == "classify_api_v1_ai_classify_post"
    assert ClassificationResponse.model_fields.keys() == {
        "label", "confidence", "model_name", "model_version"
    }
    assert operation["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/ClassificationRequest"
    )
    route = next(route for route in ai_router.routes if route.path == "/classify")
    assert any(
        dependency.call is get_classification_service
        for dependency in route.dependant.dependencies
    )
