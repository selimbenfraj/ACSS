"""Training entry points for ACSS ticket classification."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Sequence

from sklearn.pipeline import Pipeline

from ai_engine.classification.data import EXPECTED_LABELS
from ai_engine.classification.preprocessing import (
    ClassificationEstimatorConfig,
    TfidfSvmConfig,
    build_classification_pipeline,
)


@dataclass(frozen=True)
class TrainingResult:
    """A fitted estimator and its measured training metadata."""

    model: Pipeline
    config: TfidfSvmConfig
    duration_seconds: float
    sample_count: int


@dataclass(frozen=True)
class ClassificationTrainingResult:
    """Fitted pipeline and effective configuration for either supported estimator."""

    model: Pipeline
    config: ClassificationEstimatorConfig
    duration_seconds: float
    sample_count: int


def train_classification_model(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    config: ClassificationEstimatorConfig | None = None,
) -> ClassificationTrainingResult:
    """Fit the selected complete pipeline using only the supplied train split."""
    if len(train_texts) == 0 or len(train_labels) == 0:
        raise ValueError("Training texts and labels must not be empty")
    if len(train_texts) != len(train_labels):
        raise ValueError("Training texts and labels must have equal lengths")
    if any(not isinstance(text, str) or not text.strip() for text in train_texts):
        raise ValueError("Training texts must be non-empty strings")
    if any(not isinstance(label, str) or not label for label in train_labels):
        raise ValueError("Training labels must be non-empty strings")

    observed_labels = set(train_labels)
    if observed_labels != EXPECTED_LABELS:
        missing = EXPECTED_LABELS - observed_labels
        unknown = observed_labels - EXPECTED_LABELS
        details = []
        if missing:
            details.append(f"missing labels: {', '.join(sorted(missing))}")
        if unknown:
            details.append(f"unknown labels: {', '.join(sorted(unknown))}")
        raise ValueError(f"Training labels are invalid ({'; '.join(details)})")

    effective_config = config or ClassificationEstimatorConfig()
    model = build_classification_pipeline(effective_config)
    started = time.perf_counter()
    model.fit(list(train_texts), list(train_labels))
    duration = time.perf_counter() - started
    if not math.isfinite(duration):
        raise RuntimeError("Training duration measurement was not finite")

    return ClassificationTrainingResult(
        model=model,
        config=effective_config,
        duration_seconds=duration,
        sample_count=len(train_texts),
    )


def train_classifier(
    train_texts: Sequence[str],
    train_labels: Sequence[str],
    config: TfidfSvmConfig | None = None,
) -> TrainingResult:
    """Fit TF-IDF and Linear SVM using only the supplied training partition."""
    effective_config = config or TfidfSvmConfig()
    trained = train_classification_model(
        train_texts,
        train_labels,
        ClassificationEstimatorConfig(estimator="LinearSVC", tfidf=effective_config),
    )

    return TrainingResult(
        model=trained.model,
        config=effective_config,
        duration_seconds=trained.duration_seconds,
        sample_count=trained.sample_count,
    )
