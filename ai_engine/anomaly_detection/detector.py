"""Causal anomaly detectors for aggregate ticket-volume signals.

Scores are raw detector outputs, never probabilities. Each call evaluates the
current observation against history supplied by the caller; that history must
end before the evaluated time window.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import StrEnum
import math
import time
from typing import Protocol, Sequence

import numpy as np


class DetectionState(StrEnum):
    NORMAL = "NORMAL"
    ANOMALOUS = "ANOMALOUS"
    INSUFFICIENT_HISTORY = "INSUFFICIENT_HISTORY"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    DETECTOR_UNAVAILABLE = "DETECTOR_UNAVAILABLE"
    ERROR = "ERROR"


@dataclass(frozen=True)
class DetectorResult:
    detector_id: str
    detector_version: str
    feature: str
    evaluated_at: datetime
    observed: float | None
    expected: float | None
    score: float | None
    threshold: float
    is_anomaly: bool | None
    state: DetectionState
    explanation: str
    history_size: int
    latency_ms: float

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["state"] = self.state.value
        result["evaluated_at"] = self.evaluated_at.isoformat()
        return result


class Detector(Protocol):
    detector_id: str
    version: str

    def evaluate(self, history: Sequence[float], observed: float, *, evaluated_at: datetime | None = None) -> DetectorResult: ...


def _validate(history: Sequence[float], observed: float, minimum_history: int) -> tuple[list[float], float]:
    values = [float(value) for value in history]
    current = float(observed)
    if not math.isfinite(current) or any(not math.isfinite(value) for value in values):
        raise ValueError("detector inputs must be finite numeric values")
    if any(value < 0 for value in values) or current < 0:
        raise ValueError("ticket-volume signals cannot be negative")
    if minimum_history < 2:
        raise ValueError("minimum_history must be at least 2")
    return values, current


def _result(detector: str, version: str, history: Sequence[float], observed: float,
            expected: float | None, score: float | None, threshold: float,
            decision: bool | None, state: DetectionState, reason: str,
            started: float, evaluated_at: datetime | None) -> DetectorResult:
    timestamp = evaluated_at or datetime.now(timezone.utc)
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("evaluated_at must be timezone-aware")
    return DetectorResult(detector, version, "ticket_count", timestamp, observed,
                          expected, score, threshold, decision, state, reason,
                          len(history), (time.perf_counter() - started) * 1000)


@dataclass(frozen=True)
class RollingZScore:
    threshold: float = 3.0
    minimum_history: int = 8
    minimum_volume: float = 1.0
    detector_id: str = "ROLLING_ZSCORE"
    version: str = "1.0.0"

    def evaluate(self, history: Sequence[float], observed: float, *, evaluated_at: datetime | None = None) -> DetectorResult:
        started = time.perf_counter()
        values, current = _validate(history, observed, self.minimum_history)
        if self.threshold <= 0 or self.minimum_volume < 0:
            raise ValueError("threshold must be positive and minimum_volume non-negative")
        if len(values) < self.minimum_history:
            return _result(self.detector_id, self.version, values, current, None, None, self.threshold, None, DetectionState.INSUFFICIENT_HISTORY, "Historical sample is below the configured minimum", started, evaluated_at)
        mean = float(np.mean(values))
        std = float(np.std(values, ddof=1))
        if std == 0.0:
            anomalous = current >= self.minimum_volume and current != mean
            return _result(self.detector_id, self.version, values, current, mean, None, self.threshold, anomalous, DetectionState.ANOMALOUS if anomalous else DetectionState.NORMAL, "Zero historical variance; deviation is flagged without a fabricated z-score" if anomalous else "Observation matches a constant historical baseline", started, evaluated_at)
        score = (current - mean) / std
        anomalous = score >= self.threshold and current >= self.minimum_volume
        return _result(self.detector_id, self.version, values, current, mean, score, self.threshold, anomalous, DetectionState.ANOMALOUS if anomalous else DetectionState.NORMAL, "Upper-tail rolling z-score threshold evaluated against prior windows", started, evaluated_at)


@dataclass(frozen=True)
class RobustMAD:
    threshold: float = 3.5
    minimum_history: int = 8
    minimum_volume: float = 1.0
    detector_id: str = "ROBUST_MAD"
    version: str = "1.0.0"

    def evaluate(self, history: Sequence[float], observed: float, *, evaluated_at: datetime | None = None) -> DetectorResult:
        started = time.perf_counter()
        values, current = _validate(history, observed, self.minimum_history)
        if self.threshold <= 0 or self.minimum_volume < 0:
            raise ValueError("threshold must be positive and minimum_volume non-negative")
        if len(values) < self.minimum_history:
            return _result(self.detector_id, self.version, values, current, None, None, self.threshold, None, DetectionState.INSUFFICIENT_HISTORY, "Historical sample is below the configured minimum", started, evaluated_at)
        median = float(np.median(values))
        mad = float(np.median(np.abs(np.asarray(values) - median)))
        if mad == 0.0:
            return _result(self.detector_id, self.version, values, current, median, None, self.threshold, None, DetectionState.INSUFFICIENT_DATA, "MAD is zero; robust score is unavailable", started, evaluated_at)
        score = 0.67448975 * (current - median) / mad
        anomalous = score >= self.threshold and current >= self.minimum_volume
        return _result(self.detector_id, self.version, values, current, median, score, self.threshold, anomalous, DetectionState.ANOMALOUS if anomalous else DetectionState.NORMAL, "Upper-tail modified z-score based on median absolute deviation", started, evaluated_at)


@dataclass(frozen=True)
class EWMA:
    alpha: float = 0.3
    limit: float = 3.0
    minimum_history: int = 8
    minimum_volume: float = 1.0
    detector_id: str = "EWMA"
    version: str = "1.0.0"

    def evaluate(self, history: Sequence[float], observed: float, *, evaluated_at: datetime | None = None) -> DetectorResult:
        started = time.perf_counter()
        values, current = _validate(history, observed, self.minimum_history)
        if not 0 < self.alpha <= 1 or self.limit <= 0 or self.minimum_volume < 0:
            raise ValueError("EWMA alpha must be in (0, 1], limit positive, and minimum_volume non-negative")
        if len(values) < self.minimum_history:
            return _result(self.detector_id, self.version, values, current, None, None, self.limit, None, DetectionState.INSUFFICIENT_HISTORY, "Historical sample is below the configured minimum", started, evaluated_at)
        baseline = float(np.mean(values))
        state = float(values[0])
        for value in values[1:]:
            state = self.alpha * value + (1 - self.alpha) * state
        variance = float(np.var(values, ddof=1))
        denom = math.sqrt(variance * self.alpha / (2 - self.alpha) * (1 - (1 - self.alpha) ** (2 * (len(values) + 1))))
        if denom == 0:
            return _result(self.detector_id, self.version, values, current, state, None, self.limit, None, DetectionState.INSUFFICIENT_DATA, "EWMA control limit is undefined for zero-variance history", started, evaluated_at)
        expected_state = self.alpha * current + (1 - self.alpha) * state
        score = (expected_state - baseline) / denom
        anomalous = score >= self.limit and current >= self.minimum_volume
        return _result(self.detector_id, self.version, values, current, state, score, self.limit, anomalous, DetectionState.ANOMALOUS if anomalous else DetectionState.NORMAL, "Causal EWMA control statistic uses prior history to evaluate current window", started, evaluated_at)


@dataclass
class IsolationForestDetector:
    """Synthetic/development candidate; raw sklearn score is not a probability."""

    feature_names: tuple[str, ...]
    contamination: float = 0.05
    random_state: int = 42
    estimator: object | None = None
    detector_id: str = "ISOLATION_FOREST"
    version: str = "1.0.0"
    provenance: str = "synthetic"

    def fit(self, samples: Sequence[dict[str, float]]) -> "IsolationForestDetector":
        if self.provenance != "synthetic":
            raise ValueError("this training entry point only accepts explicitly synthetic provenance")
        if len(samples) < 20 or not self.feature_names:
            raise ValueError("at least 20 samples and a feature contract are required")
        matrix = _feature_matrix(samples, self.feature_names)
        from sklearn.ensemble import IsolationForest
        model = IsolationForest(contamination=self.contamination, random_state=self.random_state)
        model.fit(matrix)
        self.estimator = model
        return self

    def evaluate_features(self, features: dict[str, float], *, evaluated_at: datetime | None = None) -> DetectorResult:
        started = time.perf_counter()
        if self.estimator is None:
            return _result(self.detector_id, self.version, (), 0.0, None, None, 0.0, None, DetectionState.DETECTOR_UNAVAILABLE, "Isolation Forest candidate is not loaded", started, evaluated_at)
        matrix = _feature_matrix([features], self.feature_names)
        score = float(self.estimator.decision_function(matrix)[0])
        prediction = int(self.estimator.predict(matrix)[0])
        return _result(self.detector_id, self.version, (), float(features.get("ticket_count", 0)), None, score, 0.0, prediction == -1, DetectionState.ANOMALOUS if prediction == -1 else DetectionState.NORMAL, "Raw sklearn decision_function; negative score is anomalous, not a probability", started, evaluated_at)

    def save_skops(self, path: str) -> str:
        if self.estimator is None:
            raise RuntimeError("cannot save an untrained detector")
        import hashlib
        import skops.io as sio
        from pathlib import Path
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        sio.dump(self.estimator, destination)
        return hashlib.sha256(destination.read_bytes()).hexdigest()


def _feature_matrix(samples: Sequence[dict[str, float]], feature_names: Sequence[str]) -> np.ndarray:
    rows = []
    for sample in samples:
        if set(sample) != set(feature_names):
            raise ValueError("sample does not match the exact feature contract")
        row = [float(sample[name]) for name in feature_names]
        if any(not math.isfinite(value) for value in row):
            raise ValueError("features must be finite")
        rows.append(row)
    if not rows:
        raise ValueError("feature matrix cannot be empty")
    return np.asarray(rows, dtype=np.float64)


@dataclass(frozen=True)
class SignalDecision:
    state: DetectionState
    detector_results: tuple[DetectorResult, ...]
    anomaly_votes: int
    required_votes: int
    policy_version: str
    explanation: str


class AnomalySignalEngine:
    """Small transparent vote policy; scores are never combined as probabilities."""

    version = "vote-policy-v1"

    def __init__(self, detectors: Sequence[Detector], *, required_votes: int = 2) -> None:
        if not detectors or not 1 <= required_votes <= len(detectors):
            raise ValueError("required_votes must be between one and detector count")
        self.detectors = tuple(detectors)
        self.required_votes = required_votes

    def evaluate(self, history: Sequence[float], observed: float, *, evaluated_at: datetime | None = None) -> SignalDecision:
        results = tuple(detector.evaluate(history, observed, evaluated_at=evaluated_at) for detector in self.detectors)
        available = [result for result in results if result.is_anomaly is not None]
        if not available:
            state = DetectionState.INSUFFICIENT_HISTORY if any(result.state == DetectionState.INSUFFICIENT_HISTORY for result in results) else DetectionState.DETECTOR_UNAVAILABLE
            return SignalDecision(state, results, 0, self.required_votes, self.version, "No detector produced an evaluable decision")
        votes = sum(bool(result.is_anomaly) for result in available)
        if len(available) < self.required_votes:
            return SignalDecision(DetectionState.DETECTOR_UNAVAILABLE, results, votes, self.required_votes, self.version, "Fewer detectors were available than the configured vote requirement")
        required = self.required_votes
        return SignalDecision(DetectionState.ANOMALOUS if votes >= required else DetectionState.NORMAL, results, votes, required, self.version, "Anomaly decision is a configured count of independent detector votes; it is not a probability")


def load_isolation_forest_skops(path: str, *, expected_sha256: str, feature_names: tuple[str, ...]) -> IsolationForestDetector:
    """Fail-closed skops loader: unknown custom types are never trusted."""
    import hashlib
    from pathlib import Path
    import skops.io as sio
    artifact = Path(path)
    digest = hashlib.sha256(artifact.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise ValueError("anomaly detector artifact integrity check failed")
    unknown = set(sio.get_untrusted_types(file=artifact))
    # IsolationForest stores its fitted sklearn tree as this native estimator
    # primitive. This exact allowlist is confined to this loader and package
    # versions; no project-defined or other unknown type is trusted.
    allowed = {"sklearn.tree._tree.Tree"}
    if unknown - allowed:
        raise ValueError("anomaly detector artifact contains untrusted types")
    estimator = sio.load(artifact, trusted=sorted(unknown & allowed))
    from sklearn.ensemble import IsolationForest
    if not isinstance(estimator, IsolationForest):
        raise TypeError("artifact does not contain the expected IsolationForest")
    if getattr(estimator, "n_features_in_", None) != len(feature_names):
        raise ValueError("artifact feature dimension does not match the declared feature contract")
    return IsolationForestDetector(feature_names=feature_names, estimator=estimator)


class IsolationForestRuntimeProvider:
    """One-shot, fail-closed provider for an explicitly configured dev artifact."""

    FEATURE_NAMES = ("ticket_count", "high_priority_ratio", "negative_sentiment_ratio", "reopen_rate")

    def __init__(self, detector: IsolationForestDetector | None, state: str, diagnostic: str | None = None) -> None:
        self.detector = detector
        self.state = state
        # Safe diagnostic is a fixed code, never an exception or filesystem path.
        self.diagnostic = diagnostic

    @classmethod
    def from_environment(cls, environ=None) -> "IsolationForestRuntimeProvider":
        import os
        values = os.environ if environ is None else environ
        path = values.get("ACSS_ANOMALY_IF_ARTIFACT", "").strip()
        digest = values.get("ACSS_ANOMALY_IF_SHA256", "").strip().lower()
        manifest_path = values.get("ACSS_ANOMALY_IF_MANIFEST", "").strip()
        if not path and not digest and not manifest_path:
            return cls(None, "UNAVAILABLE", "NOT_CONFIGURED")
        if not path or not manifest_path or len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            return cls(None, "UNAVAILABLE", "INVALID_CONFIGURATION")
        try:
            import json
            from pathlib import Path
            manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
            expected_features = list(cls.FEATURE_NAMES)
            artifact_manifest = manifest["isolation_forest"]["artifact"]
            provenance = manifest["provenance"]
            if (
                manifest.get("schema_version") != "acss-anomaly-config-v2"
                or manifest.get("runtime_feature_schema_version") != "acss-window-features-v2"
                or provenance.get("dataset") != "synthetic-only"
                or manifest["isolation_forest"].get("features") != expected_features
                or artifact_manifest.get("sha256") != digest
                or Path(artifact_manifest.get("path", "")).resolve() != Path(path).resolve()
                or not str(artifact_manifest.get("provenance_status", "")).startswith("synthetic")
            ):
                return cls(None, "UNAVAILABLE", "MANIFEST_CONTRACT_MISMATCH")
            detector = load_isolation_forest_skops(path, expected_sha256=digest, feature_names=cls.FEATURE_NAMES)
        except Exception as exc:
            # Record only a type code; do not expose paths, artifact content or messages.
            return cls(None, "UNAVAILABLE", f"LOAD_FAILED:{type(exc).__name__}")
        detector.provenance = "synthetic"
        return cls(detector, "AVAILABLE")
