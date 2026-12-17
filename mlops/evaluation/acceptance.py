"""Protocol and metric checks for a frozen final classification evaluation.

Passing this technical gate does not approve a model for production or trigger
Registry promotion. Thresholds must be supplied by an authorized caller.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from numbers import Real
from typing import Mapping


REQUIRED_CLASSIFICATION_METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
)


def validate_metrics(
    metrics: Mapping[str, float], minimums: Mapping[str, float]
) -> None:
    """Require explicit finite metric floors and reject missing/invalid values."""
    if not minimums:
        raise ValueError("At least one validation threshold is required")
    failures: list[str] = []
    for name, minimum in minimums.items():
        if isinstance(minimum, bool) or not isinstance(minimum, Real) or not math.isfinite(minimum):
            failures.append(f"configured minimum for {name!r} is not a finite number")
            continue
        if name not in metrics:
            failures.append(f"missing required metric {name!r}")
            continue
        value = metrics[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            failures.append(f"metric {name!r} is not a finite number")
        elif value < minimum:
            failures.append(f"metric {name!r}={value} is below required minimum {minimum}")
    if failures:
        raise ValueError("Model validation failed: " + "; ".join(failures))


@dataclass(frozen=True)
class FinalEvaluationEvidence:
    """Aggregate provenance and protocol facts for one final test evaluation."""

    metrics: Mapping[str, float]
    metric_minimums: Mapping[str, float]
    dataset_provenance: str
    dataset_version: str
    evaluation_split: str
    protocol_frozen: bool
    evaluation_count: int
    test_used_for_selection: bool
    test_used_for_calibration: bool
    dataset_fingerprint: str | None = None
    code_commit_sha: str | None = None
    protocol_fingerprint: str | None = None


@dataclass(frozen=True)
class FinalEvaluationDecision:
    """Technical gate result; it is not a production approval or promotion."""

    accepted: bool
    reasons: tuple[str, ...]
    dataset_provenance: str
    dataset_version: str
    metrics: Mapping[str, float]
    metric_minimums: Mapping[str, float]
    evaluation_split: str = ""
    protocol_frozen: bool = False
    evaluation_count: int = 0
    test_used_for_selection: bool = True
    test_used_for_calibration: bool = True
    dataset_fingerprint: str | None = None
    code_commit_sha: str | None = None
    protocol_fingerprint: str | None = None


def evaluate_final_test_acceptance(
    evidence: FinalEvaluationEvidence,
) -> FinalEvaluationDecision:
    """Check one frozen final-test result against caller-supplied metric floors.

    Invalid policy configuration raises ``ValueError``. Invalid evaluation
    evidence returns a rejected decision. The function never chooses a model,
    reads data, logs to MLflow, or promotes a Registry alias.
    """
    if not isinstance(evidence, FinalEvaluationEvidence):
        raise TypeError("evidence must be FinalEvaluationEvidence")
    if not isinstance(evidence.dataset_provenance, str) or not evidence.dataset_provenance.strip():
        raise ValueError("dataset_provenance must be explicitly supplied")
    if not isinstance(evidence.dataset_version, str) or not evidence.dataset_version.strip():
        raise ValueError("dataset_version must be explicitly supplied")
    if not isinstance(evidence.metrics, Mapping):
        raise ValueError("metrics must be a mapping of calculated scalar values")
    if not isinstance(evidence.metric_minimums, Mapping) or not evidence.metric_minimums:
        raise ValueError("At least one approved metric minimum is required")
    if any(not isinstance(name, str) for name in evidence.metric_minimums):
        raise ValueError("Metric threshold names must be strings")
    unknown_thresholds = set(evidence.metric_minimums) - set(REQUIRED_CLASSIFICATION_METRICS)
    if unknown_thresholds:
        raise ValueError("Thresholds contain unsupported metrics: " + ", ".join(sorted(unknown_thresholds)))
    for name, minimum in evidence.metric_minimums.items():
        if (
            isinstance(minimum, bool)
            or not isinstance(minimum, Real)
            or not math.isfinite(minimum)
            or not 0.0 <= minimum <= 1.0
        ):
            raise ValueError(f"configured minimum for {name!r} must be finite and in [0, 1]")

    reasons: list[str] = []
    if evidence.evaluation_split != "test":
        reasons.append("final acceptance requires the test split")
    if evidence.protocol_frozen is not True:
        reasons.append("evaluation protocol was not frozen before test access")
    if (
        isinstance(evidence.evaluation_count, bool)
        or not isinstance(evidence.evaluation_count, int)
        or evidence.evaluation_count != 1
    ):
        reasons.append("final test evaluation must occur exactly once")
    if evidence.test_used_for_selection is not False:
        reasons.append("test metrics were used for model selection")
    if evidence.test_used_for_calibration is not False:
        reasons.append("test metrics were used for calibration")
    if not isinstance(evidence.metrics, Mapping):
        reasons.append("metrics evidence is not a mapping")
        missing_metrics = list(REQUIRED_CLASSIFICATION_METRICS)
    else:
        missing_metrics = [name for name in REQUIRED_CLASSIFICATION_METRICS if name not in evidence.metrics]
    if missing_metrics:
        reasons.append("missing required metrics: " + ", ".join(missing_metrics))
    if isinstance(evidence.metrics, Mapping):
        for name in REQUIRED_CLASSIFICATION_METRICS:
            if name not in evidence.metrics:
                continue
            value = evidence.metrics[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                reasons.append(f"metric {name!r} must be finite and in [0, 1]")
    if not reasons:
        try:
            validate_metrics(evidence.metrics, evidence.metric_minimums)
        except ValueError as exc:
            reasons.append(str(exc))

    return FinalEvaluationDecision(
        accepted=not reasons,
        reasons=tuple(reasons),
        dataset_provenance=evidence.dataset_provenance,
        dataset_version=evidence.dataset_version,
        metrics=dict(evidence.metrics),
        metric_minimums=dict(evidence.metric_minimums),
        evaluation_split=evidence.evaluation_split,
        protocol_frozen=evidence.protocol_frozen,
        evaluation_count=evidence.evaluation_count,
        test_used_for_selection=evidence.test_used_for_selection,
        test_used_for_calibration=evidence.test_used_for_calibration,
        dataset_fingerprint=evidence.dataset_fingerprint,
        code_commit_sha=evidence.code_commit_sha,
        protocol_fingerprint=evidence.protocol_fingerprint,
    )
