"""Configurable metric checks that request investigation without retraining."""

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from numbers import Real
from typing import Mapping


@dataclass(frozen=True)
class MonitoringThresholds:
    classification_macro_f1_minimum: float | None = None
    model_latency_ms_maximum: float | None = None
    data_drift_share_maximum: float | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("classification_macro_f1_minimum", self.classification_macro_f1_minimum),
            ("model_latency_ms_maximum", self.model_latency_ms_maximum),
            ("data_drift_share_maximum", self.data_drift_share_maximum),
        ):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.classification_macro_f1_minimum is not None and not 0 <= self.classification_macro_f1_minimum <= 1:
            raise ValueError("classification_macro_f1_minimum must be in [0, 1]")
        if self.data_drift_share_maximum is not None and not 0 <= self.data_drift_share_maximum <= 1:
            raise ValueError("data_drift_share_maximum must be in [0, 1]")
        if self.model_latency_ms_maximum is not None and self.model_latency_ms_maximum < 0:
            raise ValueError("model_latency_ms_maximum must be non-negative")

    @classmethod
    def from_env(cls) -> "MonitoringThresholds":
        return cls(
            classification_macro_f1_minimum=_optional_float("ACSS_MACRO_F1_MINIMUM"),
            model_latency_ms_maximum=_optional_float("ACSS_MODEL_LATENCY_MS_MAXIMUM"),
            data_drift_share_maximum=_optional_float("ACSS_DATA_DRIFT_SHARE_MAXIMUM"),
        )


def _optional_float(name: str) -> float | None:
    value = os.getenv(name, "").strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc


def investigations_required(
    observed: Mapping[str, float], thresholds: MonitoringThresholds | None = None
) -> list[str]:
    """Return reasons for investigation; missing observations never become zeroes."""
    policy = thresholds or MonitoringThresholds.from_env()
    checks = (
        ("classification_macro_f1", policy.classification_macro_f1_minimum, "minimum"),
        ("model_latency_ms", policy.model_latency_ms_maximum, "maximum"),
        ("data_drift_share", policy.data_drift_share_maximum, "maximum"),
    )
    reasons: list[str] = []
    for metric_name, threshold, comparison in checks:
        if threshold is None:
            continue
        if metric_name not in observed:
            reasons.append(f"{metric_name} is configured for monitoring but no observation was supplied")
            continue
        value = observed[metric_name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            reasons.append(f"{metric_name} observation is not finite")
            continue
        if comparison == "minimum" and value < threshold:
            reasons.append(f"{metric_name}={value} is below {threshold}")
        elif comparison == "maximum" and value > threshold:
            reasons.append(f"{metric_name}={value} is above {threshold}")
    return reasons
