"""MLflow adapter for aggregate classification run metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

from mlops.mlflow.tracking import (
    log_json_artifact,
    log_metrics,
    log_sklearn_model,
    start_experiment_run,
)
from ai_engine.classification.provenance import collect_runtime_metadata

if TYPE_CHECKING:
    from ai_engine.classification.service import ClassificationServiceResult


METRIC_NAMES = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
)
PREPROCESSING_CONTRACT = "pii>tfidf>classifier:v1"
LABEL_CONTRACT = '["Change","Incident","Problem","Request"]'
CONFIDENCE_METHOD = "predict_proba:max_class_probability"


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
    protocol_metadata: Mapping[str, Any] | None = None,
) -> str:
    """Log safe metrics, protocol/runtime provenance, and optional model artifact."""
    if protocol_metadata is not None and not isinstance(protocol_metadata, Mapping):
        raise TypeError("protocol_metadata must be a mapping")
    protocol = dict(protocol_metadata or {})
    protocol.setdefault("dataset_fingerprint", result.dataset_fingerprint)
    protocol.setdefault("fingerprint_algorithm", "sha256")
    protocol.setdefault("fingerprint_scope", ["train", "validation"])
    config = result.config
    anonymizer_version = result.model.named_steps["pii"].version
    classifier = result.model.named_steps["classifier"]
    confidence_supported = callable(getattr(classifier, "predict_proba", None))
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
        "acss.preprocessing.contract": PREPROCESSING_CONTRACT,
        "acss.label.contract": LABEL_CONTRACT,
        "acss.confidence.method": (
            CONFIDENCE_METHOD if confidence_supported else "unsupported"
        ),
        # predict_proba exposes estimates; calibration is not implied by the API.
        "acss.confidence.calibrated": "false",
        "acss.code.version": result.code_version,
        "acss.code.state": result.code_state,
        "acss.code.fingerprint": result.working_tree_fingerprint or "unavailable",
        "acss.code.fingerprint.complete": str(
            result.code_fingerprint_complete
        ).lower(),
        "acss.code.fingerprint.scope": result.code_fingerprint_scope,
        "acss.code.fingerprint.status": result.code_fingerprint_status,
        "acss.code.untracked_source_files": (
            str(result.untracked_source_files_included)
            if result.untracked_source_files_included is not None
            else "unavailable"
        ),
    }
    dataset_fingerprint = protocol.get("dataset_fingerprint")
    if dataset_fingerprint is not None:
        digest = dataset_fingerprint.removeprefix("sha256:") if isinstance(
            dataset_fingerprint, str
        ) else ""
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError("dataset_fingerprint must be a SHA-256 fingerprint")
        dataset_fingerprint = f"sha256:{digest}"
        params["dataset_fingerprint"] = dataset_fingerprint
        tags["acss.dataset.fingerprint"] = dataset_fingerprint

    selection = protocol.get("selection")
    if selection is not None:
        if not isinstance(selection, Mapping):
            raise TypeError("protocol selection metadata must be a mapping")
        selected = selection.get("is_selected")
        selected_estimator = selection.get("selected_estimator")
        metric = selection.get("metric")
        if not isinstance(selected, bool):
            raise ValueError("selection metadata must identify is_selected as a boolean")
        if not isinstance(selected_estimator, str) or not selected_estimator:
            raise ValueError("selection metadata must identify selected_estimator")
        if not isinstance(metric, str) or not metric:
            raise ValueError("selection metadata must identify its metric")
        tags["acss.selection.selected"] = str(selected).lower()
        tags["acss.selection.estimator"] = selected_estimator
        tags["acss.selection.metric"] = metric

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
        protocol_artifact = {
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
            "working_tree_fingerprint": result.working_tree_fingerprint,
            "code_fingerprint_complete": result.code_fingerprint_complete,
            "code_fingerprint_scope": result.code_fingerprint_scope,
            "untracked_source_files_included": result.untracked_source_files_included,
            "code_fingerprint_status": result.code_fingerprint_status,
            "training_duration_seconds": result.training.duration_seconds,
            "run_id": run_id,
            "runtime": collect_runtime_metadata(),
        }
        if protocol:
            selection_metadata = protocol.get("selection")
            if (
                isinstance(selection_metadata, Mapping)
                and selection_metadata.get("is_selected") is True
            ):
                protocol["selection"] = {
                    **selection_metadata,
                    "selected_run_id": run_id,
                }
            protocol_artifact["reproducibility"] = protocol
        log_json_artifact(
            protocol_artifact,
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
