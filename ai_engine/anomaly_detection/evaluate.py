"""Window-level and incident-interval evaluation helpers."""

from __future__ import annotations

from collections.abc import Sequence
import math
from statistics import median

from mlops.evaluation.anomaly_metrics import evaluate_anomalies


def evaluate_window_predictions(
    y_true: Sequence[int], y_pred: Sequence[int], *, scores: Sequence[float] | None = None,
) -> dict[str, object]:
    """Calculate classification metrics from observed labels and decisions."""
    if any(value not in {0, 1} for value in (*y_true, *y_pred)):
        raise ValueError("anomaly labels and predictions must be binary")
    metrics = evaluate_anomalies(y_true, y_pred)
    tp = sum(a == 1 and b == 1 for a, b in zip(y_true, y_pred))
    fp = sum(a == 0 and b == 1 for a, b in zip(y_true, y_pred))
    fn = sum(a == 1 and b == 0 for a, b in zip(y_true, y_pred))
    tn = sum(a == 0 and b == 0 for a, b in zip(y_true, y_pred))
    output: dict[str, object] = {**metrics, "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}
    if scores is not None:
        if len(scores) != len(y_true) or any(not math.isfinite(float(item)) for item in scores):
            raise ValueError("scores must be finite and match labels")
        if len(set(y_true)) == 2:
            from sklearn.metrics import average_precision_score, roc_auc_score
            output["pr_auc"] = float(average_precision_score(y_true, scores))
            output["roc_auc"] = float(roc_auc_score(y_true, scores))
    return output


def match_incident_intervals(
    predictions: Sequence[tuple[int, bool]], intervals: Sequence[tuple[int, int]],
) -> dict[str, object]:
    """Match predictions to intervals; each incident can yield one detection."""
    ordered_intervals = sorted(intervals)
    if any(start > end for start, end in ordered_intervals) or any(
        current[0] <= previous[1]
        for previous, current in zip(ordered_intervals, ordered_intervals[1:])
    ):
        raise ValueError("incident intervals must be ordered, valid, and non-overlapping")
    detected: set[int] = set()
    false_alerts = 0
    for index, flagged in predictions:
        if not flagged:
            continue
        match = next((position for position, (start, end) in enumerate(intervals) if start <= index <= end), None)
        if match is None:
            false_alerts += 1
        else:
            detected.add(match)
    delays = [min(index for index, flagged in predictions if flagged and start <= index <= end) - start
              for incident, (start, end) in enumerate(intervals) if incident in detected]
    return {
        "incident_count": len(intervals), "detected_incidents": len(detected),
        "detection_rate": len(detected) / len(intervals) if intervals else None,
        "missed_incidents": len(intervals) - len(detected), "false_alerts": false_alerts,
        "detection_delay_windows": delays,
        "median_detection_delay_windows": float(median(delays)) if delays else None,
    }
