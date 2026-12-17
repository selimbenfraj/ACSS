"""Compare synthetic classification estimators and track aggregate results."""

from __future__ import annotations

import argparse
import json
import math
from numbers import Real
from pathlib import Path
import sys
from typing import Any

from mlflow import MlflowClient

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from ai_engine.classification.data import TextClassificationSplit  # noqa: E402
from ai_engine.classification.evaluate import evaluate_classifier  # noqa: E402
from ai_engine.classification.provenance import (  # noqa: E402
    classification_dataset_fingerprint,
)
from ai_engine.classification.preprocessing import (  # noqa: E402
    ClassificationEstimatorConfig,
)
from ai_engine.classification.service import (  # noqa: E402
    ClassificationServiceResult,
    run_classification_service,
)
from ai_engine.classification.tracking import log_classification_result  # noqa: E402
from mlops.mlflow.config import get_config  # noqa: E402
from mlops.mlflow.registry import register_run_model  # noqa: E402
from scripts.synthetic_classification_baseline import (  # noqa: E402
    MODEL_CONFIG,
    SPLIT_CONFIGURATION,
    SPLIT_SEED,
    SyntheticSplit,
    create_synthetic_splits,
)


ESTIMATORS = ("LinearSVC", "LogisticRegression")
SELECTION_RULE = "max validation f1_macro, then accuracy, then prefer LinearSVC"
SELECTION_POLICY = {
    "metric": "f1_macro",
    "direction": "maximize",
    "tie_breakers": [
        {"metric": "accuracy", "direction": "maximize"},
        {"estimator_preference": ["LinearSVC"]},
    ],
    "selection_split": "validation",
    "test_metrics_used": False,
}
REQUIRED_METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
)
SYNTHETIC_MODEL_NAME = "acss-synthetic-classification-synthetic-v1"
# This floor exercises existing Registry validation only; it is not an ACSS
# business acceptance threshold.
SYNTHETIC_REGISTRY_MINIMUMS = {"f1_macro": 0.0}


class ClassificationWorkflowError(RuntimeError):
    """A failed workflow stage and the safe state completed before the failure."""

    def __init__(
        self,
        stage: str,
        partial_result: dict[str, Any],
        failure_type: str = "unknown",
    ):
        self.stage = stage
        self.partial_result = dict(partial_result)
        self.partial_result.setdefault("workflow_status", "incomplete")
        self.failure_type = failure_type
        super().__init__(
            f"Classification experiment workflow failed during {stage} ({failure_type})"
        )


def _metric_subset(result: dict[str, Any]) -> dict[str, float]:
    return {name: float(result[name]) for name in REQUIRED_METRICS}


def _as_split(split: SyntheticSplit) -> TextClassificationSplit:
    return TextClassificationSplit(texts=split.texts, labels=split.labels)


def _fit_candidates(
    splits: dict[str, SyntheticSplit],
) -> dict[str, ClassificationServiceResult]:
    results = {}
    for estimator in ESTIMATORS:
        config = ClassificationEstimatorConfig(
            estimator=estimator,
            tfidf=MODEL_CONFIG,
            logistic_max_iter=1000,
        )
        results[estimator] = run_classification_service(
            _as_split(splits["train"]),
            _as_split(splits["validation"]),
            config=config,
            dataset_provenance="synthetic",
            dataset_version="synthetic-v1",
            split_seed=SPLIT_SEED,
            test_size=len(splits["test"].examples),
            tracking=False,
        )
    return results


def _select_estimator(
    results: dict[str, ClassificationServiceResult],
) -> str:
    """Apply the documented deterministic rule using validation metrics only."""
    return max(
        ESTIMATORS,
        key=lambda name: (
            results[name].validation_metrics["f1_macro"],
            results[name].validation_metrics["accuracy"],
            name == "LinearSVC",
        ),
    )


def _verify_logged_runs(
    run_ids: dict[str, str],
    results: dict[str, ClassificationServiceResult],
    selected: str,
    test_metrics: dict[str, Any],
    protocols: dict[str, dict[str, Any]],
    selected_run_id: str,
) -> None:
    client = MlflowClient(tracking_uri=get_config().tracking_uri)
    for estimator, run_id in run_ids.items():
        result = results[estimator]
        run = client.get_run(run_id)
        expected_tags = {
            "acss.component": "classification",
            "acss.task": "multilingual_type",
            "acss.run.kind": "training",
            "acss.dataset.provenance": "synthetic",
            "acss.dataset.version": "synthetic-v1",
            "acss.model.family": estimator,
            "acss.anonymizer.version": "1.0.0",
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
            "acss.dataset.fingerprint": protocols[estimator]["dataset_fingerprint"],
            "acss.selection.selected": str(estimator == selected).lower(),
            "acss.selection.estimator": selected,
            "acss.selection.metric": "f1_macro",
            "acss.selection.run_id": selected_run_id,
        }
        for key, value in expected_tags.items():
            if run.data.tags.get(key) != value:
                raise AssertionError(f"MLflow tag verification failed for {key}")
        for key, value in {
            "estimator": estimator,
            "anonymizer_version": "1.0.0",
            "dataset_provenance": "synthetic",
            "dataset_version": "synthetic-v1",
            "dataset_size": "48",
            "train_size": "24",
            "validation_size": "12",
            "test_size": "12",
            "random_seed": str(SPLIT_SEED),
            "estimator_random_state": str(MODEL_CONFIG.random_state),
            "dataset_fingerprint": protocols[estimator]["dataset_fingerprint"],
        }.items():
            if run.data.params.get(key) != value:
                raise AssertionError(f"MLflow parameter verification failed for {key}")
        tfidf = json.loads(run.data.params["tfidf_configuration"])
        if tfidf != json.loads(json.dumps(MODEL_CONFIG.to_dict(), sort_keys=True)):
            raise AssertionError("MLflow TF-IDF configuration mismatch")
        estimator_config = json.loads(run.data.params["estimator_configuration"])
        if estimator_config["random_state"] != MODEL_CONFIG.random_state:
            raise AssertionError("MLflow estimator random-state mismatch")
        for name, value in _metric_subset(result.validation_metrics).items():
            if run.data.metrics.get(name) != value:
                raise AssertionError(f"MLflow metric verification failed for {name}")
            if run.data.metrics.get(f"validation_{name}") != value:
                raise AssertionError(f"MLflow metric verification failed for validation_{name}")
        if estimator == selected:
            for name, value in _metric_subset(test_metrics).items():
                if run.data.metrics.get(f"test_{name}") != value:
                    raise AssertionError(f"MLflow metric verification failed for test_{name}")

        root_items = client.list_artifacts(run_id)
        root_directories = {Path(item.path).name for item in root_items if item.is_dir}
        root_files = {Path(item.path).name for item in root_items if not item.is_dir}
        allowed_root_directories = {frozenset({"configuration", "evaluation"})}
        if estimator == selected:
            allowed_root_directories.add(
                frozenset({"configuration", "evaluation", "model"})
            )
        if frozenset(root_directories) not in allowed_root_directories or root_files:
            raise AssertionError("Unexpected MLflow artifacts were logged")
        expected_files = {
            "configuration": {"classification_protocol.json"},
            "evaluation": {"validation_report.json"},
        }
        if estimator == selected:
            expected_files["evaluation"].add("test_report.json")
        for directory, file_names in expected_files.items():
            items = client.list_artifacts(run_id, directory)
            if {Path(item.path).name for item in items} != file_names:
                raise AssertionError("Unexpected MLflow artifacts were logged")
            for name in file_names:
                downloaded = client.download_artifacts(run_id, f"{directory}/{name}")
                text = Path(downloaded).read_text(encoding="utf-8")
                if any(
                    marker in text
                    for marker in (
                        "synthpiiuser",
                        "synthetichost",
                        "privatepath",
                        "192.0.2.10",
                    )
                ):
                    raise AssertionError("Source values leaked into MLflow artifacts")
                if name == "classification_protocol.json":
                    artifact = json.loads(text)
                    if artifact.get("run_id") != run_id:
                        raise AssertionError("Reproducibility artifact has the wrong run ID")
                    if artifact.get("reproducibility") != protocols[estimator]:
                        raise AssertionError("Reproducibility protocol does not match the run")
                    if not artifact.get("runtime", {}).get("python_version"):
                        raise AssertionError("Runtime metadata is missing Python version")

    selected_run = client.get_run(selected_run_id)
    logged_models = client.search_logged_models(
        experiment_ids=[selected_run.info.experiment_id],
        filter_string=f"source_run_id = '{selected_run_id}'",
        max_results=1000,
    )
    selected_models = [
        model
        for model in logged_models
        if model.name == "model" and model.source_run_id == selected_run_id
    ]
    if len(selected_models) != 1:
        raise AssertionError("Selected run must contain exactly one logged model")
    if getattr(selected_models[0].status, "name", str(selected_models[0].status)).upper() != "READY":
        raise AssertionError("Selected logged model is not ready")


def _verify_registered_version(
    *,
    model_name: str,
    version: int,
    run_id: str,
    estimator: str,
    dataset_fingerprint: str,
) -> dict[str, str]:
    client = MlflowClient(tracking_uri=get_config().tracking_uri)
    registered = client.get_model_version(model_name, str(version))
    status = getattr(registered.status, "name", str(registered.status)).upper()
    if status != "READY":
        raise AssertionError("Registered candidate version is not ready")
    if registered.run_id != run_id:
        raise AssertionError("Registered candidate does not reference the selected run")
    expected_tags = {
        "acss.source_run_id": run_id,
        "acss.dataset.provenance": "synthetic",
        "acss.dataset.version": "synthetic-v1",
        "acss.dataset.fingerprint": dataset_fingerprint,
        "acss.model.family": estimator,
    }
    if any(registered.tags.get(key) != value for key, value in expected_tags.items()):
        raise AssertionError("Registered candidate metadata does not match its source run")
    try:
        alias_version = client.get_model_version_by_alias(model_name, "candidate")
    except Exception:
        alias_version = None
    if alias_version is not None and str(alias_version.version) == str(version):
        raise AssertionError("Registration unexpectedly assigned the candidate alias")
    return {
        "model_name": model_name,
        "version": str(version),
        "alias_assigned": "false",
        "source_run_id": run_id,
    }


def _register_candidate_run(
    *,
    run_id: str,
    estimator: str,
    dataset_fingerprint: str,
    prior_state: dict[str, Any] | None = None,
) -> dict[str, str]:
    partial: dict[str, Any] = dict(prior_state or {})
    partial.update({
        "selected_estimator": estimator,
        "selected_run_id": run_id,
        "dataset_fingerprint": dataset_fingerprint,
    })
    try:
        version = register_run_model(
            run_id,
            SYNTHETIC_MODEL_NAME,
            minimums=SYNTHETIC_REGISTRY_MINIMUMS,
        )
    except Exception as exc:
        raise ClassificationWorkflowError(
            "registration", partial, type(exc).__name__
        ) from None
    partial["registered_version"] = str(version)
    try:
        return _verify_registered_version(
            model_name=SYNTHETIC_MODEL_NAME,
            version=version,
            run_id=run_id,
            estimator=estimator,
            dataset_fingerprint=dataset_fingerprint,
        )
    except Exception as exc:
        raise ClassificationWorkflowError(
            "registry_verification", partial, type(exc).__name__
        ) from None


def register_selected_synthetic_run(run_id: str) -> dict[str, str]:
    """Register a previously tracked selected synthetic run without training."""
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string")
    try:
        run = MlflowClient(tracking_uri=get_config().tracking_uri).get_run(run_id)
        tags = run.data.tags
        estimator = tags.get("acss.model.family", "")
        dataset_fingerprint = tags.get("acss.dataset.fingerprint", "")
        if getattr(run.info.status, "name", str(run.info.status)).upper() != "FINISHED":
            raise ValueError("Source run is not finished")
        if tags.get("acss.run.kind") != "training":
            raise ValueError("Source run is not a training run")
        if tags.get("acss.dataset.provenance") != "synthetic":
            raise ValueError("Only explicitly synthetic runs can use this Registry path")
        if tags.get("acss.dataset.version") != "synthetic-v1":
            raise ValueError("Source run is not synthetic-v1")
        if tags.get("acss.selection.selected") != "true":
            raise ValueError("Source run was not selected by the experiment")
        if tags.get("acss.selection.run_id") != run_id:
            raise ValueError("Source run does not identify itself as the selected run")
        if tags.get("acss.selection.metric") != "f1_macro":
            raise ValueError("Source run has an incompatible selection policy")
        if tags.get("acss.selection.estimator") != estimator:
            raise ValueError("Source run selection family does not match its model family")
        if estimator not in ESTIMATORS:
            raise ValueError("Source run has an unsupported estimator family")
        if tags.get("acss.anonymizer.version") != "1.0.0":
            raise ValueError("Source run has an incompatible anonymizer version")
        digest = dataset_fingerprint.removeprefix("sha256:")
        if (
            not dataset_fingerprint.startswith("sha256:")
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("Source run is missing a valid dataset fingerprint")
        for metric in REQUIRED_METRICS:
            value = run.data.metrics.get(metric)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
            ):
                raise ValueError(f"Source run is missing a finite validation metric {metric}")
    except Exception as exc:
        raise ClassificationWorkflowError(
            "source_run_validation",
            {"selected_run_id": run_id},
            type(exc).__name__,
        ) from None

    return _register_candidate_run(
        run_id=run_id,
        estimator=estimator,
        dataset_fingerprint=dataset_fingerprint,
    )


def track_synthetic_comparison(*, register_candidate: bool = False) -> dict[str, Any]:
    """Train, select, track and optionally register the selected synthetic model.

    Registry operations are opt-in. Registration consumes the selected run's
    logged model and never calls the training service again.
    """
    splits = create_synthetic_splits()
    fingerprint = classification_dataset_fingerprint(
        {name: _as_split(split) for name, split in splits.items()},
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
    )
    try:
        results = _fit_candidates(splits)
    except Exception as exc:
        raise ClassificationWorkflowError(
            "training",
            {"dataset_fingerprint": fingerprint},
            type(exc).__name__,
        ) from None
    selected = _select_estimator(results)

    # Test data is first evaluated after the estimator has been selected.
    test_split = splits["test"]
    try:
        test_metrics = evaluate_classifier(
            results[selected].model,
            test_split.texts,
            test_split.labels,
        )
    except Exception as exc:
        raise ClassificationWorkflowError(
            "test_evaluation",
            {"dataset_fingerprint": fingerprint, "selected_estimator": selected},
            type(exc).__name__,
        ) from None

    protocols = {
        estimator: {
            "dataset_fingerprint": fingerprint,
            "fingerprint_algorithm": "sha256",
            "fingerprint_scope": ["train", "validation", "test"],
            "split_configuration": SPLIT_CONFIGURATION,
            "candidate_model_families": list(ESTIMATORS),
            "selection": {
                **SELECTION_POLICY,
                "selected_estimator": selected,
                "is_selected": estimator == selected,
            },
        }
        for estimator in ESTIMATORS
    }
    run_ids: dict[str, str] = {}
    try:
        selected_result = results[selected]
        run_ids[selected] = log_classification_result(
            selected_result,
            test_metrics=test_metrics,
            log_model=True,
            protocol_metadata=protocols[selected],
        )
        protocols[selected]["selection"]["selected_run_id"] = run_ids[selected]
        for estimator, result in results.items():
            if estimator == selected:
                continue
            protocols[estimator]["selection"]["selected_run_id"] = run_ids[selected]
            run_ids[estimator] = log_classification_result(
                result,
                protocol_metadata=protocols[estimator],
            )
        client = MlflowClient(tracking_uri=get_config().tracking_uri)
        for run_id in run_ids.values():
            client.set_tag(run_id, "acss.selection.run_id", run_ids[selected])
    except Exception as exc:
        raise ClassificationWorkflowError(
            "tracking",
            {
                "dataset_fingerprint": fingerprint,
                "selected_estimator": selected,
                "selected_run_id": run_ids.get(selected),
                "run_ids": dict(run_ids),
            },
            type(exc).__name__,
        ) from None

    try:
        _verify_logged_runs(
            run_ids, results, selected, test_metrics, protocols, run_ids[selected]
        )
    except Exception as exc:
        raise ClassificationWorkflowError(
            "tracking_verification",
            {
                "dataset_fingerprint": fingerprint,
                "selected_estimator": selected,
                "selected_run_id": run_ids[selected],
                "run_ids": dict(run_ids),
            },
            type(exc).__name__,
        ) from None

    registry_result: dict[str, str] | None = None
    if register_candidate:
        run_id = run_ids[selected]
        registry_result = _register_candidate_run(
            run_id=run_id,
            estimator=selected,
            dataset_fingerprint=fingerprint,
            prior_state={"run_ids": dict(run_ids)},
        )

    return {
        "workflow_status": "completed",
        "experiment": get_config().experiment_name("auto_triage"),
        "run_ids": run_ids,
        "validation_metrics": {
            name: _metric_subset(result.validation_metrics)
            for name, result in results.items()
        },
        "selected_estimator": selected,
        "selected_run_id": run_ids[selected],
        "selection_rule": SELECTION_RULE,
        "dataset_fingerprint": fingerprint,
        "test_metrics": _metric_subset(test_metrics),
        "dataset_size": 48,
        "split_sizes": {name: len(split.examples) for name, split in splits.items()},
        "anonymizer_version": results[selected].model.named_steps["pii"].version,
        "code_version": results[selected].code_version,
        "working_tree_state": results[selected].code_state,
        "working_tree_fingerprint": results[selected].working_tree_fingerprint,
        "code_fingerprint_complete": results[selected].code_fingerprint_complete,
        "code_fingerprint_scope": results[selected].code_fingerprint_scope,
        "code_fingerprint_status": results[selected].code_fingerprint_status,
        "registry_used": register_candidate,
        "registry": registry_result,
        "model_artifact_logged": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    registry_options = parser.add_mutually_exclusive_group()
    registry_options.add_argument(
        "--register-candidate",
        action="store_true",
        help="register the winner from this run of the experiment",
    )
    registry_options.add_argument(
        "--register-run-id",
        help="register a previously tracked selected synthetic run without training",
    )
    arguments = parser.parse_args()
    try:
        if arguments.register_run_id:
            registry_result = register_selected_synthetic_run(arguments.register_run_id)
            result = {
                "workflow_status": "completed",
                "registry_used": True,
                "registry": registry_result,
                "selected_run_id": arguments.register_run_id,
            }
        else:
            result = track_synthetic_comparison(
                register_candidate=arguments.register_candidate
            )
    except ClassificationWorkflowError as exc:
        print(
            json.dumps(
                {
                    "workflow_status": "failed",
                    "stage": exc.stage,
                    "failure_type": exc.failure_type,
                    "partial_result": exc.partial_result,
                },
                indent=2,
                sort_keys=True,
            ),
            file=sys.stderr,
        )
        raise SystemExit(1) from None
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
