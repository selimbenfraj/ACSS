"""Compare synthetic classification estimators and track aggregate results."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

from mlflow import MlflowClient

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from ai_engine.classification.data import TextClassificationSplit  # noqa: E402
from ai_engine.classification.evaluate import evaluate_classifier  # noqa: E402
from ai_engine.classification.preprocessing import (  # noqa: E402
    ClassificationEstimatorConfig,
)
from ai_engine.classification.service import (  # noqa: E402
    ClassificationServiceResult,
    run_classification_service,
)
from ai_engine.classification.tracking import log_classification_result  # noqa: E402
from mlops.mlflow.config import get_config  # noqa: E402
from scripts.synthetic_classification_baseline import (  # noqa: E402
    MODEL_CONFIG,
    SPLIT_SEED,
    SyntheticSplit,
    create_synthetic_splits,
)


ESTIMATORS = ("LinearSVC", "LogisticRegression")
SELECTION_RULE = "max validation f1_macro, then accuracy, then prefer LinearSVC"
REQUIRED_METRICS = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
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
        if root_directories != {"configuration", "evaluation"} or root_files:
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


def track_synthetic_comparison() -> dict[str, Any]:
    splits = create_synthetic_splits()
    results = _fit_candidates(splits)
    selected = _select_estimator(results)

    # Test data is first evaluated after the estimator has been selected.
    test_split = splits["test"]
    test_metrics = evaluate_classifier(
        results[selected].model,
        test_split.texts,
        test_split.labels,
    )

    run_ids = {}
    for estimator, result in results.items():
        run_ids[estimator] = log_classification_result(
            result,
            test_metrics=test_metrics if estimator == selected else None,
        )
    _verify_logged_runs(run_ids, results, selected, test_metrics)

    return {
        "experiment": get_config().experiment_name("auto_triage"),
        "run_ids": run_ids,
        "validation_metrics": {
            name: _metric_subset(result.validation_metrics)
            for name, result in results.items()
        },
        "selected_estimator": selected,
        "selection_rule": SELECTION_RULE,
        "test_metrics": _metric_subset(test_metrics),
        "dataset_size": 48,
        "split_sizes": {name: len(split.examples) for name, split in splits.items()},
        "anonymizer_version": results[selected].model.named_steps["pii"].version,
        "code_version": results[selected].code_version,
        "working_tree_state": results[selected].code_state,
        "registry_used": False,
        "model_artifact_logged": False,
    }


def main() -> None:
    print(json.dumps(track_synthetic_comparison(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
