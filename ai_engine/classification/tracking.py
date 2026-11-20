"""MLflow adapter for aggregate classification run metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mlops.mlflow.tracking import (
    log_json_artifact,
    log_metrics,
    log_sklearn_model,
    start_experiment_run,
)

if TYPE_CHECKING:
    from ai_engine.classification.service import ClassificationServiceResult


METRIC_NAMES = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
)


def _metrics(result: dict[str, Any]) -> dict[str, float]:
    return {name: float(result[name]) for name in METRIC_NAMES}


def _report_artifact(
    result: dict[str, Any],
    *,
    dataset_provenance: str,
    dataset_version: str,
    split: str,
) -> dict[str, Any]:
    return {
        "dataset_provenance": dataset_provenance,
        "dataset_version": dataset_version,
        "split": split,
        "labels": result["labels"],
        "metrics": _metrics(result),
        "classification_report": result["classification_report"],
        "confusion_matrix": result["confusion_matrix"],
    }


def log_classification_result(
    result: ClassificationServiceResult,
    *,
    component: str = "auto_triage",
    task: str = "multilingual_type",
    test_metrics: dict[str, Any] | None = None,
    log_model: bool = False,
) -> str:
    """Log safe params, tags, metrics, and aggregate artifacts; never logs a model."""
    config = result.config
    anonymizer_version = result.model.named_steps["pii"].version
    params = {
        "estimator": config.estimator,
        "tfidf_configuration": config.tfidf.to_dict(),
        "estimator_configuration": config.to_dict()["classifier"],
        "anonymizer_version": anonymizer_version,
        "dataset_provenance": result.dataset_provenance,
        "dataset_version": result.dataset_version,
        "dataset_size": result.train_size + result.validation_size + result.test_size,
        "train_size": result.train_size,
        "validation_size": result.validation_size,
        "test_size": result.test_size,
        "random_seed": (
            result.split_seed
            if result.split_seed is not None
            else config.tfidf.random_state
        ),
        "estimator_random_state": config.tfidf.random_state,
        "training_duration_seconds": result.training.duration_seconds,
    }
    tags = {
        "acss.component": "classification",
        "acss.task": task,
        "acss.run.kind": "training",
        "acss.dataset.provenance": result.dataset_provenance,
        "acss.dataset.version": result.dataset_version,
        "acss.model.family": config.estimator,
        "acss.anonymizer.version": anonymizer_version,
        "acss.code.version": result.code_version,
        "acss.code.state": result.code_state,
    }
    run_id = ""
    with start_experiment_run(
        component,
        run_name=f"classification-{config.estimator.lower()}-{result.dataset_version}",
        parameters=params,
        tags=tags,
    ) as run:
        run_id = run.info.run_id
        validation = _metrics(result.validation_metrics)
        log_metrics(validation)
        log_metrics({f"validation_{name}": value for name, value in validation.items()})
        log_json_artifact(
            _report_artifact(
                result.validation_metrics,
                dataset_provenance=result.dataset_provenance,
                dataset_version=result.dataset_version,
                split="validation",
            ),
            "evaluation/validation_report.json",
        )
        log_json_artifact(
            {
                "estimator_configuration": config.to_dict(),
                "dataset_provenance": result.dataset_provenance,
                "dataset_version": result.dataset_version,
                "train_size": result.train_size,
                "validation_size": result.validation_size,
                "test_size": result.test_size,
                "random_seed": (
                    result.split_seed
                    if result.split_seed is not None
                    else config.tfidf.random_state
                ),
                "estimator_random_state": config.tfidf.random_state,
                "anonymizer_version": anonymizer_version,
                "code_version": result.code_version,
                "code_state": result.code_state,
                "training_duration_seconds": result.training.duration_seconds,
            },
            "configuration/classification_protocol.json",
        )
        if test_metrics is not None:
            test = _metrics(test_metrics)
            log_metrics({f"test_{name}": value for name, value in test.items()})
            log_json_artifact(
                _report_artifact(
                    test_metrics,
                    dataset_provenance=result.dataset_provenance,
                    dataset_version=result.dataset_version,
                    split="test",
                ),
                "evaluation/test_report.json",
            )
        if log_model:
            # No input example is supplied; MLflow receives the fitted pipeline,
            # not source rows or raw examples.
            anonymizer_type = type(result.model.named_steps["pii"])
            log_sklearn_model(
                result.model,
                serialization_format="skops",
                skops_trusted_types=[
                    f"{anonymizer_type.__module__}.{anonymizer_type.__qualname__}"
                ],
            )
    return run_id
