"""Synthetic-only reproducible Isolation Forest candidate training."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
from typing import Sequence

from ai_engine.anomaly_detection.detector import IsolationForestDetector


@dataclass(frozen=True)
class TrainingResult:
    detector: IsolationForestDetector
    sample_count: int
    feature_names: tuple[str, ...]
    random_seed: int
    training_seconds: float
    dataset_fingerprint: str


def train_synthetic_isolation_forest(
    samples: Sequence[dict[str, float]], *, feature_names: tuple[str, ...],
    random_seed: int = 42, contamination: float = 0.05,
) -> TrainingResult:
    """Train only data explicitly supplied as synthetic fixture rows."""
    if len(samples) < 20:
        raise ValueError("synthetic training requires at least 20 rows")
    canonical = json.dumps(samples, sort_keys=True, separators=(",", ":"), allow_nan=False)
    fingerprint = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    detector = IsolationForestDetector(
        feature_names=feature_names, contamination=contamination,
        random_state=random_seed, provenance="synthetic",
    )
    started = time.perf_counter()
    detector.fit(samples)
    elapsed = time.perf_counter() - started
    return TrainingResult(detector, len(samples), feature_names, random_seed, elapsed, fingerprint)
