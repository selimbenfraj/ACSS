"""Anomaly metrics that require observed labels and measured latency values."""

from __future__ import annotations

import math
from typing import Any, Sequence

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def evaluate_anomalies(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    detection_latencies_seconds: Sequence[float] | None = None,
) -> dict[str, float]:
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true and y_pred must be non-empty sequences of equal length")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    true_negative, false_positive, false_negative, _ = matrix.ravel()
    metrics = {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }
    if false_positive + true_negative:
        metrics["false_positive_rate"] = float(
            false_positive / (false_positive + true_negative)
        )
    if detection_latencies_seconds is not None:
        if len(detection_latencies_seconds) == 0:
            raise ValueError("detection_latencies_seconds cannot be empty")
        if any(not math.isfinite(value) or value < 0 for value in detection_latencies_seconds):
            raise ValueError("detection latencies must be finite and non-negative")
        metrics["detection_latency_seconds"] = float(
            sum(detection_latencies_seconds) / len(detection_latencies_seconds)
        )
    return metrics
