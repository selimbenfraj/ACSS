"""Reusable classification orchestration with optional MLflow tracking."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import subprocess

from ai_engine.classification.data import TextClassificationSplit
from ai_engine.classification.evaluate import evaluate_classifier
from ai_engine.classification.preprocessing import ClassificationEstimatorConfig
from ai_engine.classification.train import (
    ClassificationTrainingResult,
    train_classification_model,
)
from sklearn.pipeline import Pipeline


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ClassificationServiceResult:
    """Training, validation, provenance, and optional tracking result."""

    training: ClassificationTrainingResult
    validation_metrics: dict[str, object]
    dataset_provenance: str
    dataset_version: str
    split_seed: int | None
    code_version: str
    code_state: str
    train_size: int
    validation_size: int
    test_size: int
    run_id: str | None = None

    @property
    def model(self) -> Pipeline:
        return self.training.model

    @property
    def config(self) -> ClassificationEstimatorConfig:
        return self.training.config


def get_code_provenance() -> tuple[str, str]:
    """Return the HEAD revision with dirty state, or explicit unavailable values."""
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unavailable", "working-tree-state-unavailable"
    if not revision:
        return "unavailable", "working-tree-state-unavailable"
    if status.strip():
        return f"git:{revision}+dirty", "working-tree-modified"
    return f"git:{revision}", "clean"


def run_classification_service(
    training_data: TextClassificationSplit,
    validation_data: TextClassificationSplit,
    *,
    config: ClassificationEstimatorConfig | None = None,
    dataset_provenance: str,
    dataset_version: str,
    split_seed: int | None = None,
    test_size: int = 0,
    component: str = "auto_triage",
    task: str = "multilingual_type",
    tracking: bool = False,
) -> ClassificationServiceResult:
    """Fit and validate a classifier; optionally log metadata through the adapter."""
    if not isinstance(training_data, TextClassificationSplit):
        raise TypeError("training_data must be a TextClassificationSplit")
    if not isinstance(validation_data, TextClassificationSplit):
        raise TypeError("validation_data must be a TextClassificationSplit")
    if not isinstance(dataset_provenance, str) or not dataset_provenance.strip():
        raise ValueError("dataset_provenance must be a non-empty string")
    if not isinstance(dataset_version, str) or not dataset_version.strip():
        raise ValueError("dataset_version must be a non-empty string")
    if isinstance(test_size, bool) or not isinstance(test_size, int) or test_size < 0:
        raise ValueError("test_size must be a non-negative integer")
    if split_seed is not None and (
        isinstance(split_seed, bool) or not isinstance(split_seed, int) or split_seed < 0
    ):
        raise ValueError("split_seed must be a non-negative integer when provided")

    training = train_classification_model(
        training_data.texts,
        training_data.labels,
        config,
    )
    metrics = evaluate_classifier(
        training.model,
        validation_data.texts,
        validation_data.labels,
    )
    code_version, code_state = get_code_provenance()
    result = ClassificationServiceResult(
        training=training,
        validation_metrics=metrics,
        dataset_provenance=dataset_provenance,
        dataset_version=dataset_version,
        split_seed=split_seed,
        code_version=code_version,
        code_state=code_state,
        train_size=len(training_data.texts),
        validation_size=len(validation_data.texts),
        test_size=test_size,
    )
    if tracking:
        from ai_engine.classification.tracking import log_classification_result

        run_id = log_classification_result(result, component=component, task=task)
        result = replace(result, run_id=run_id)
    return result
