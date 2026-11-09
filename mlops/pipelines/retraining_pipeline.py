"""Investigation signal for future retraining; this module does not retrain models."""

from __future__ import annotations

from typing import Mapping

from mlops.monitoring.thresholds import MonitoringThresholds, investigations_required


def retraining_investigation_reasons(
    observed_metrics: Mapping[str, float],
    thresholds: MonitoringThresholds | None = None,
) -> list[str]:
    """Return threshold breaches for human investigation; never starts training."""
    return investigations_required(observed_metrics, thresholds)
