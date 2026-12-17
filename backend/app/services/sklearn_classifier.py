"""scikit-learn probability adapter for the API's existing classifier contract."""

from __future__ import annotations

from numbers import Real
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator

from backend.app.services.classification_service import (
    ClassifierMetadata,
    ClassifierOutput,
    InvalidClassifierOutput,
    SUPPORTED_LABELS,
)


class UnsupportedConfidenceError(ValueError):
    """The estimator cannot provide class-probability estimates safely."""


class SklearnClassifierAdapter:
    """Adapt a fitted sklearn probability estimator without inventing scores.

    The adapter uses ``predict_proba`` and selects the class with the largest
    probability. It never converts ``decision_function`` output into confidence.
    Calibration is described by metadata and is not inferred from the estimator
    type or performed by this adapter.
    """

    def __init__(self, estimator: Any, metadata: ClassifierMetadata) -> None:
        if not isinstance(estimator, BaseEstimator):
            raise TypeError("estimator must be a scikit-learn estimator")
        if not callable(getattr(estimator, "predict_proba", None)):
            raise UnsupportedConfidenceError(
                "Estimator must expose predict_proba; decision scores are not confidence"
            )
        if not isinstance(metadata, ClassifierMetadata):
            raise TypeError("metadata must be ClassifierMetadata")
        if metadata.confidence_method != "predict_proba:max_class_probability":
            raise ValueError("sklearn probability adapter requires predict_proba confidence metadata")
        classes = getattr(estimator, "classes_", None)
        if classes is None or len(classes) != len(SUPPORTED_LABELS):
            raise ValueError("Estimator must be fitted with all supported classification labels")
        if any(not isinstance(label, (str, np.str_)) for label in classes):
            raise ValueError("Estimator classes must be strings")
        if {str(label) for label in classes} != SUPPORTED_LABELS:
            raise ValueError("Estimator classes do not match the supported classification labels")
        self._estimator = estimator
        self.metadata = metadata

    def predict(self, text: str) -> ClassifierOutput:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        classes = getattr(self._estimator, "classes_", None)
        try:
            probabilities = np.asarray(self._estimator.predict_proba([text]))
        except Exception:
            raise RuntimeError("Estimator probability prediction failed") from None
        if probabilities.ndim != 2 or probabilities.shape != (1, len(classes)):
            raise InvalidClassifierOutput("Estimator returned an invalid probability matrix")
        row = probabilities[0]
        if (
            not np.issubdtype(row.dtype, np.number)
            or np.issubdtype(row.dtype, np.complexfloating)
            or not np.isfinite(row).all()
            or (row < 0.0).any()
            or (row > 1.0).any()
            or not np.isclose(float(row.sum()), 1.0, rtol=1e-6, atol=1e-8)
        ):
            raise InvalidClassifierOutput("Estimator returned invalid class probabilities")
        label = classes[int(np.argmax(row))]
        if not isinstance(label, (str, np.str_)):
            raise InvalidClassifierOutput("Estimator returned a non-string class label")
        confidence = row[int(np.argmax(row))]
        if isinstance(confidence, bool) or not isinstance(confidence.item(), Real):
            raise InvalidClassifierOutput("Estimator returned a non-numeric class probability")
        return ClassifierOutput(label=str(label), confidence=float(confidence))
