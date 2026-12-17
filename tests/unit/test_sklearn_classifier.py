import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.svm import LinearSVC

from backend.app.services.classification_service import (
    ClassifierMetadata,
    InvalidClassifierOutput,
)
from backend.app.services.sklearn_classifier import (
    SklearnClassifierAdapter,
    UnsupportedConfidenceError,
)


def _metadata(*, calibrated=False):
    return ClassifierMetadata(
        model_name="synthetic-adapter-test",
        model_version="test-1",
        model_family="LogisticRegression",
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        artifact_source="development",
        confidence_method="predict_proba:max_class_probability",
        confidence_calibrated=calibrated,
        development_only=True,
        anonymizer_version="1.0.0",
    )


class ProbabilityEstimator(BaseEstimator):
    """Fitted-estimator test double; it performs no training or artifact loading."""

    classes_ = np.asarray(["Incident", "Request", "Problem", "Change"])

    def __init__(self, probabilities):
        self.probabilities = probabilities
        self.received = []

    def predict_proba(self, texts):
        self.received.extend(texts)
        return np.asarray([self.probabilities])


def test_adapter_uses_highest_predict_proba_value_and_metadata():
    estimator = ProbabilityEstimator([0.05, 0.75, 0.1, 0.1])
    adapter = SklearnClassifierAdapter(estimator, _metadata())

    output = adapter.predict("synthetic request")

    assert output.label == "Request"
    assert output.confidence == pytest.approx(0.75)
    assert estimator.received == ["synthetic request"]
    assert adapter.metadata.confidence_method == "predict_proba:max_class_probability"
    assert adapter.metadata.confidence_calibrated is False


def test_adapter_allows_explicit_calibration_metadata_without_claiming_to_verify_it():
    adapter = SklearnClassifierAdapter(
        ProbabilityEstimator([0.1, 0.7, 0.1, 0.1]), _metadata(calibrated=True)
    )

    assert adapter.metadata.confidence_calibrated is True


def test_adapter_rejects_uncalibrated_linearsvc_without_training():
    with pytest.raises(UnsupportedConfidenceError, match="must expose predict_proba"):
        SklearnClassifierAdapter(LinearSVC(), _metadata())


@pytest.mark.parametrize(
    "probabilities",
    [
        [0.2, 0.2, 0.2, 0.2],  # does not sum to one
        [0.2, -0.1, 0.5, 0.4],
        [0.2, 1.1, 0.3, -0.6],
        [0.2, np.nan, 0.4, 0.4],
        [0.5, 0.5],  # class count mismatch
    ],
)
def test_adapter_rejects_invalid_probability_output(probabilities):
    adapter = SklearnClassifierAdapter(ProbabilityEstimator(probabilities), _metadata())

    with pytest.raises(InvalidClassifierOutput):
        adapter.predict("synthetic text")


def test_adapter_rejects_incompatible_confidence_metadata():
    metadata = ClassifierMetadata(
        model_name="synthetic-adapter-test",
        model_version="test-1",
        model_family="LinearSVC",
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        artifact_source="development",
        confidence_method="decision_function",
        confidence_calibrated=False,
        development_only=True,
    )
    with pytest.raises(ValueError, match="requires predict_proba"):
        SklearnClassifierAdapter(ProbabilityEstimator([0.2] * 4), metadata)


def test_adapter_rejects_estimator_with_incomplete_label_mapping():
    class IncompleteEstimator(ProbabilityEstimator):
        classes_ = np.asarray(["Incident", "Request"])

    with pytest.raises(ValueError, match="all supported classification labels"):
        SklearnClassifierAdapter(IncompleteEstimator([0.5, 0.5]), _metadata())


def test_metadata_rejects_non_boolean_calibration_claim():
    with pytest.raises(ValueError, match="confidence_calibrated"):
        ClassifierMetadata(
            model_name="bad-metadata",
            model_version="test",
            model_family="test",
            dataset_provenance="synthetic",
            dataset_version="synthetic-v1",
            artifact_source="development",
            confidence_method="predict_proba:max_class_probability",
            confidence_calibrated=1,
        )
