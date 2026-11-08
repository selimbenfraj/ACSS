"""Adapter for logging an already-trained Hugging Face XLM-RoBERTa classifier."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Mapping, Sequence

from mlops.mlflow.registry import register_run_model
from mlops.mlflow.tracking import (
    log_transformers_model,
    start_experiment_run,
)
from mlops.pipelines.training_pipeline import log_training_evaluation


REQUIRED_CLASSIFICATION_METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
)


@dataclass(frozen=True)
class XLMRTrainingMetadata:
    model_identifier: str
    dataset_version: str
    learning_rate: float
    batch_size: int
    epochs: int
    max_sequence_length: int
    optimizer: str
    training_configuration: Mapping[str, Any]
    evaluation_configuration: Mapping[str, Any]
    label_mapping: Mapping[str, str]


@dataclass(frozen=True)
class XLMRLoggingResult:
    run_id: str
    logged_model_id: str | None
    registered_model_name: str | None = None
    registered_model_version: int | None = None


def _validate_metadata(metadata: XLMRTrainingMetadata) -> None:
    for field_name in ("model_identifier", "dataset_version", "optimizer"):
        if not getattr(metadata, field_name).strip():
            raise ValueError(f"{field_name} is required")
    if not math.isfinite(metadata.learning_rate) or metadata.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    for field_name in ("batch_size", "epochs", "max_sequence_length"):
        if getattr(metadata, field_name) < 1:
            raise ValueError(f"{field_name} must be positive")
    if not metadata.label_mapping:
        raise ValueError("label_mapping is required")


def log_xlmr_training_result(
    trained_model: Any,
    metadata: XLMRTrainingMetadata,
    *,
    evaluation_metrics: Mapping[str, float],
    classification_report: Mapping[str, Any],
    confusion_matrix: Sequence[Sequence[int]],
    training_duration_seconds: float,
    registered_model_name: str | None = None,
    registration_minimums: Mapping[str, float] | None = None,
) -> XLMRLoggingResult:
    """Log an existing model and evaluation without loading data or retraining.

    ``trained_model`` should be an MLflow Transformers-compatible Pipeline or the
    component mapping required by ``mlflow.transformers.log_model``. Metrics and
    duration are accepted from the real training/evaluation pipeline. Only aggregate
    reports, configs, and labels are logged; ticket inputs and examples are excluded.
    Registration is opt-in and additionally requires validation thresholds.
    """
    _validate_metadata(metadata)
    missing_metrics = [
        name for name in REQUIRED_CLASSIFICATION_METRICS if name not in evaluation_metrics
    ]
    if missing_metrics:
        raise ValueError(f"Missing evaluation metrics: {', '.join(missing_metrics)}")
    if any(
        isinstance(evaluation_metrics[name], bool)
        or not isinstance(evaluation_metrics[name], Real)
        or not math.isfinite(evaluation_metrics[name])
        for name in REQUIRED_CLASSIFICATION_METRICS
    ):
        raise ValueError("Classification evaluation metrics must be finite numbers")
    if not isinstance(training_duration_seconds, Real) or not math.isfinite(
        training_duration_seconds
    ) or training_duration_seconds < 0:
        raise ValueError("training_duration_seconds must be finite and non-negative")
    if not classification_report or not confusion_matrix:
        raise ValueError("classification_report and confusion_matrix are required")
    if bool(registered_model_name) != bool(registration_minimums):
        raise ValueError(
            "Provide both registered_model_name and registration_minimums to register"
        )

    metrics = {name: float(value) for name, value in evaluation_metrics.items()}
    metrics["training_duration_seconds"] = float(training_duration_seconds)
    parameters = {
        "model_identifier": metadata.model_identifier,
        "dataset_version": metadata.dataset_version,
        "learning_rate": metadata.learning_rate,
        "batch_size": metadata.batch_size,
        "epochs": metadata.epochs,
        "max_sequence_length": metadata.max_sequence_length,
        "optimizer": metadata.optimizer,
        "training_configuration": dict(metadata.training_configuration),
        "evaluation_configuration": dict(metadata.evaluation_configuration),
    }
    artifacts = {
        "evaluation/classification_report.json": dict(classification_report),
        "evaluation/confusion_matrix.json": {
            "matrix": [list(row) for row in confusion_matrix]
        },
        "evaluation/evaluation_configuration.json": dict(metadata.evaluation_configuration),
        "training/training_configuration.json": dict(metadata.training_configuration),
        "metadata/label_mapping.json": dict(metadata.label_mapping),
    }

    with start_experiment_run(
        "auto_triage",
        run_name="xlm-roberta-classification",
        parameters=parameters,
        tags={"acss.model_family": "xlm-roberta", "acss.model_scope": "acss-classification"},
    ) as run:
        log_training_evaluation(metrics, json_artifacts=artifacts)
        model_info = log_transformers_model(
            trained_model,
            task="text-classification",
            model_config=None,
        )
        run_id = run.info.run_id
        model_id = getattr(model_info, "model_id", None)

    registered_version = None
    if registered_model_name is not None:
        registered_version = register_run_model(
            run_id,
            registered_model_name,
            minimums=registration_minimums or {},
        )
    return XLMRLoggingResult(
        run_id=run_id,
        logged_model_id=model_id,
        registered_model_name=registered_model_name,
        registered_model_version=registered_version,
    )
