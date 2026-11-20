"""Evaluation helpers for trained classification models."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Sequence

from sklearn.pipeline import Pipeline

from ai_engine.classification.data import EXPECTED_LABELS
from mlops.evaluation.classification_metrics import evaluate_classification


REQUIRED_METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
)


def evaluate_classifier(
    model: Pipeline,
    texts: Sequence[str],
    labels: Sequence[str],
) -> dict[str, Any]:
    """Predict and calculate the contract metrics for a supplied evaluation split."""
    if len(texts) == 0 or len(labels) == 0:
        raise ValueError("Evaluation texts and labels must not be empty")
    if len(texts) != len(labels):
        raise ValueError("Evaluation texts and labels must have equal lengths")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Evaluation texts must be non-empty strings")
    observed_labels = set(labels)
    if observed_labels != EXPECTED_LABELS:
        missing = EXPECTED_LABELS - observed_labels
        unknown = observed_labels - EXPECTED_LABELS
        details = []
        if missing:
            details.append(f"missing labels: {', '.join(sorted(missing))}")
        if unknown:
            details.append(f"unknown labels: {', '.join(sorted(unknown))}")
        raise ValueError(f"Evaluation labels are invalid ({'; '.join(details)})")

    predictions = model.predict(list(texts))
    result = evaluate_classification(list(labels), predictions.tolist())

    missing = [name for name in REQUIRED_METRICS if name not in result]
    if missing:
        raise ValueError(f"Evaluation is missing required metrics: {', '.join(missing)}")
    for name in REQUIRED_METRICS:
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f"Evaluation metric {name!r} must be a finite number")
    return result
