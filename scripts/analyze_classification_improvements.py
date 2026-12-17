"""Run Chapter 28 validation-only LinearSVC experiments locally.

The script requires the already generated Chapter 27 splits and artifacts. It
never regenerates them, uses no remote tracking, and evaluates test once after
validation selection. Reports contain aggregates only, never ticket text/IDs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from typing import Any

import joblib
import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

BASE = Path(r"D:\acss\ACSS-local-experiments\multilingual_tickets_v8")
SPLIT_DIR = BASE / "splits"
CHAPTER27_DIR = BASE / "baseline_models"
LANGUAGE_METADATA = REPOSITORY_ROOT / "data" / "processed" / "multilingual_tickets_model_ready.csv"
OUTPUT_DIR = BASE / "model_improvement"
EXPERIMENT_NAME = "acss-classification-improvement-ch28"
DATASET_VERSION = "kaggle-v8-derived-splits-v1"
DATASET_PROVENANCE = "project-owner-approved-internal-academic-experiment"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _load_language_map(split_dir: Path, metadata_path: Path) -> dict[str, str]:
    """Read only ID, label and language columns; validate the one-to-one join."""
    metadata = pd.read_csv(
        metadata_path,
        usecols=["ticket_id", "type", "language"],
        dtype="string",
        keep_default_na=False,
        encoding="utf-8",
    )
    if metadata["ticket_id"].eq("").any() or metadata["ticket_id"].duplicated().any():
        raise ValueError("Language metadata IDs are empty or duplicated")
    split_frame = pd.read_csv(
        split_dir / "validation.csv",
        usecols=["ticket_id", "type"],
        dtype="string",
        keep_default_na=False,
        encoding="utf-8",
    )
    joined = split_frame.merge(
        metadata,
        on="ticket_id",
        how="left",
        suffixes=("_split", "_metadata"),
        validate="one_to_one",
        indicator=True,
    )
    if (
        len(joined) != len(split_frame)
        or not joined["_merge"].eq("both").all()
        or not joined["type_split"].eq(joined["type_metadata"]).all()
        or joined["language"].eq("").any()
    ):
        raise ValueError("Validation language metadata failed the ID/label integrity join")
    return dict(zip(joined["ticket_id"].astype(str), joined["language"].astype(str), strict=True))


def _validation_languages(split_dir: Path, language_by_id: dict[str, str]) -> list[str]:
    frame = pd.read_csv(
        split_dir / "validation.csv",
        usecols=["ticket_id"],
        dtype="string",
        keep_default_na=False,
        encoding="utf-8",
    )
    try:
        return [language_by_id[str(ticket_id)] for ticket_id in frame["ticket_id"]]
    except KeyError:
        raise ValueError("A validation ID is missing from the language metadata") from None


def _metric_scalars(metrics: dict[str, Any]) -> dict[str, float]:
    keys = (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    )
    return {key: float(metrics[key]) for key in keys}


def _language_comparison(
    labels: tuple[str, ...],
    baseline_predictions: list[str],
    selected_predictions: list[str],
    languages: list[str],
    *,
    additional_predictions: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    from ai_engine.classification.baselines import calculate_classification_metrics

    additional = additional_predictions or {}
    if not (
        len(labels) == len(baseline_predictions) == len(selected_predictions) == len(languages)
        and all(len(predictions) == len(labels) for predictions in additional.values())
    ):
        raise ValueError("Language data does not align with validation predictions")
    result: dict[str, Any] = {}
    for language in sorted(set(languages)):
        positions = [index for index, value in enumerate(languages) if value == language]
        truth = [labels[index] for index in positions]
        before = calculate_classification_metrics(
            truth, [baseline_predictions[index] for index in positions]
        )
        after = calculate_classification_metrics(
            truth, [selected_predictions[index] for index in positions]
        )
        row = {
            "support": len(positions),
            "baseline_accuracy": before["accuracy"],
            "baseline_f1_macro": before["f1_macro"],
            "selected_accuracy": after["accuracy"],
            "selected_f1_macro": after["f1_macro"],
            "delta_accuracy": float(after["accuracy"]) - float(before["accuracy"]),
            "delta_f1_macro": float(after["f1_macro"]) - float(before["f1_macro"]),
            "selected_per_class": after["per_class"],
        }
        row["additional_models"] = {}
        for model_name, predictions in additional.items():
            model_metrics = calculate_classification_metrics(
                truth, [predictions[index] for index in positions]
            )
            row["additional_models"][model_name] = {
                "accuracy": model_metrics["accuracy"],
                "f1_macro": model_metrics["f1_macro"],
                "delta_f1_macro_vs_baseline": float(model_metrics["f1_macro"])
                - float(before["f1_macro"]),
            }
        result[language] = row
    return result


def _save_confusion_plot(path: Path, matrix: list[list[int]], labels: list[str], title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    values = np.asarray(matrix)
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(values, cmap="Blues")
    axis.set(
        xticks=range(len(labels)),
        yticks=range(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Prédiction",
        ylabel="Vérité terrain",
        title=title,
    )
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, str(int(values[row, column])), ha="center", va="center")
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _log_mlflow(
    output: Path,
    experiments: dict[str, Any],
    selected_name: str,
    selected_test_metrics: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, str]:
    from mlops.mlflow.tracking import (
        log_json_artifact,
        log_metrics,
        log_artifact,
        start_experiment_run,
    )

    store = output / "mlflow_store"
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(store / 'mlflow.db').as_posix()}"
    os.environ["ACSS_MLFLOW_LOCAL_STORE"] = str(store)
    os.environ["MLFLOW_EXPERIMENT_AUTO_TRIAGE"] = EXPERIMENT_NAME
    run_ids: dict[str, str] = {}
    for name, experiment in experiments.items():
        candidate = experiment["candidate"]
        tags = {
            "acss.component": "classification",
            "acss.task": "multilingual_type",
            "acss.run.kind": "training",
            "acss.dataset.provenance": DATASET_PROVENANCE,
            "acss.dataset.version": DATASET_VERSION,
            "acss.model.family": "LinearSVC",
            "acss.anonymizer.version": "1.0.0",
            "acss.selection.selected": str(name == selected_name).lower(),
            "acss.selection.metric": "validation_f1_macro",
            "acss.code.version": protocol["code_version"],
            "acss.code.state": protocol["code_state"],
            "acss.split.manifest.sha256": protocol["split_manifest_sha256"],
        }
        parameters = {
            "experiment_configuration": candidate.configuration,
            "dataset_provenance": DATASET_PROVENANCE,
            "dataset_version": DATASET_VERSION,
            "split_manifest_sha256": protocol["split_manifest_sha256"],
            "train_size": protocol["split_sizes"]["train"],
            "validation_size": protocol["split_sizes"]["validation"],
            "random_seed": 42,
            "training_duration_seconds": experiment["training_duration_seconds"],
        }
        with start_experiment_run(
            "auto_triage",
            run_name=f"chapter28-{name}",
            parameters=parameters,
            tags=tags,
        ) as run:
            run_ids[name] = run.info.run_id
            metrics = experiment["validation_metrics"]
            log_metrics({f"validation_{key}": value for key, value in _metric_scalars(metrics).items()})
            log_json_artifact(
                {
                    "candidate": name,
                    "split": "validation",
                    "metrics": _metric_scalars(metrics),
                    "per_class": metrics["per_class"],
                    "classification_report": metrics["classification_report"],
                    "confusion_matrix": metrics["confusion_matrix"],
                },
                "evaluation/validation.json",
            )
            log_json_artifact(protocol, "configuration/protocol.json")
            if name == selected_name:
                log_metrics({f"test_{key}": value for key, value in _metric_scalars(selected_test_metrics).items()})
                log_artifact(
                    str(output / "selected_pipeline.joblib"),
                    artifact_path="selected_model",
                )
    return run_ids


def resume_tracking(output_dir: Path = OUTPUT_DIR) -> dict[str, str]:
    """Complete local tracking from persisted aggregates without retraining."""
    from mlflow import MlflowClient

    from mlops.mlflow.tracking import (
        log_artifact,
        log_json_artifact,
        log_metrics,
        start_experiment_run,
    )

    output = output_dir.expanduser().resolve()
    comparison_path = output / "experiment_comparison.json"
    if not comparison_path.is_file() or not (output / "selected_pipeline.joblib").is_file():
        raise FileNotFoundError("Saved Chapter 28 reports or selected model are missing")
    document = json.loads(comparison_path.read_text(encoding="utf-8"))
    protocol = document["protocol"]
    experiments = document["validation_experiments"]
    selected_name = document["selection"]["name"]
    store = output / "mlflow_store"
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(store / 'mlflow.db').as_posix()}"
    os.environ["ACSS_MLFLOW_LOCAL_STORE"] = str(store)
    os.environ["MLFLOW_EXPERIMENT_AUTO_TRIAGE"] = EXPERIMENT_NAME
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError("The Chapter 28 local MLflow experiment was not created")
    existing = client.search_runs([experiment.experiment_id], max_results=100)
    latest_by_name: dict[str, Any] = {}
    for run in existing:
        name = run.info.run_name
        if name and (name not in latest_by_name or run.info.start_time > latest_by_name[name].info.start_time):
            latest_by_name[name] = run

    completed: dict[str, str] = {}
    for name, row in experiments.items():
        original_name = f"chapter28-{name}"
        recovery_name = f"chapter28-recovery-{name}"
        options = [
            candidate_run
            for candidate_run in (
                latest_by_name.get(original_name),
                latest_by_name.get(recovery_name),
            )
            if candidate_run is not None
        ]
        prior = max(options, key=lambda candidate_run: candidate_run.info.start_time) if options else None
        if prior is not None and prior.info.status == "RUNNING":
            # The interrupted skops model-flavor conversion left an open run.
            # Preserve the record and mark its actual incomplete status.
            client.set_terminated(prior.info.run_id, status="FAILED")
        if prior is not None and prior.info.status == "FINISHED":
            client.set_tag(prior.info.run_id, "acss.run.kind", "training")
            completed[name] = prior.info.run_id
            continue

        is_selected = name == selected_name
        tags = {
            "acss.component": "classification",
            "acss.task": "multilingual_type",
            "acss.run.kind": "training",
            "acss.dataset.provenance": DATASET_PROVENANCE,
            "acss.dataset.version": DATASET_VERSION,
            "acss.model.family": "LinearSVC",
            "acss.anonymizer.version": "1.0.0",
            "acss.selection.selected": str(is_selected).lower(),
            "acss.selection.metric": "validation_f1_macro",
            "acss.code.version": protocol["code_version"],
            "acss.code.state": protocol["code_state"],
            "acss.split.manifest.sha256": protocol["split_manifest_sha256"],
        }
        params = {
            "experiment_configuration": row["configuration"],
            "dataset_provenance": DATASET_PROVENANCE,
            "dataset_version": DATASET_VERSION,
            "split_manifest_sha256": protocol["split_manifest_sha256"],
            "train_size": protocol["split_sizes"]["train"],
            "validation_size": protocol["split_sizes"]["validation"],
            "random_seed": 42,
            "training_duration_seconds": row["training_duration_seconds"],
        }
        with start_experiment_run(
            "auto_triage", run_name=recovery_name, parameters=params, tags=tags
        ) as run:
            completed[name] = run.info.run_id
            log_metrics({f"validation_{key}": value for key, value in row["validation_metrics"].items()})
            log_json_artifact(
                {
                    "candidate": name,
                    "split": "validation",
                    "metrics": row["validation_metrics"],
                    "per_class": row["per_class"],
                    "confusion_matrix": json.loads(
                        (output / "confusion_matrices" / f"{name}.json").read_text(encoding="utf-8")
                    )["matrix"],
                },
                "evaluation/validation.json",
            )
            log_json_artifact(protocol, "configuration/protocol.json")
            if is_selected:
                test_result = document["test_final_selected_model"]
                log_metrics({f"test_{key}": value for key, value in test_result["metrics"].items()})
                log_json_artifact(
                    {key: value for key, value in test_result.items() if key != "selected_configuration"},
                    "evaluation/final_test.json",
                )
                error_report = json.loads(
                    (output / "error_analysis.json").read_text(encoding="utf-8")
                )
                for section in ("baseline", "selected"):
                    if "by_text_length" in error_report[section]:
                        error_report[section]["by_character_length"] = error_report[section].pop(
                            "by_text_length"
                        )
                log_json_artifact(error_report, "evaluation/error_analysis.json")
                log_artifact(
                    str(output / "selected_pipeline.joblib"),
                    artifact_path="selected_model",
                )

    document["mlflow"] = {
        "experiment": EXPERIMENT_NAME,
        "tracking": "local SQLite isolated under this output directory",
        "remote_tracking_used": False,
        "registry_used": False,
        "selected_model_artifact_format": "joblib file artifact; no MLflow model flavor",
        "run_ids": completed,
    }
    _write_json(comparison_path, document)
    return completed


def analyze_character_languages(
    split_dir: Path = SPLIT_DIR,
    chapter27_dir: Path = CHAPTER27_DIR,
    language_metadata: Path = LANGUAGE_METADATA,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    """Repeat only the char-only train/validation analysis; never touch test."""
    from ai_engine.classification.baselines import calculate_classification_metrics
    from ai_engine.classification.data import load_generated_classification_splits
    from ai_engine.classification.model_improvement import build_improvement_candidates
    from ai_engine.classification.predict import load_classifier
    from mlops.mlflow.tracking import log_json_artifact, log_metrics, start_experiment_run

    split_dir = split_dir.expanduser().resolve()
    chapter27_dir = chapter27_dir.expanduser().resolve()
    language_metadata = language_metadata.expanduser().resolve()
    output = output_dir.expanduser().resolve()
    result_path = output / "character_language_analysis.json"
    if not output.is_dir() or not (chapter27_dir / "selected_pipeline.joblib").is_file():
        raise FileNotFoundError("Chapter 28 outputs or Chapter 27 model are unavailable")
    if result_path.exists():
        raise FileExistsError("Character language report already exists; refusing to overwrite it")
    splits = load_generated_classification_splits(split_dir)
    languages = _validation_languages(split_dir, _load_language_map(split_dir, language_metadata))
    baseline = load_classifier(chapter27_dir / "selected_pipeline.joblib")
    baseline_predictions = [str(value) for value in baseline.predict(list(splits.validation.texts))]
    candidate = build_improvement_candidates()["char_only_3_5"]
    candidate.model.fit(list(splits.train.texts), list(splits.train.labels))
    char_predictions = [str(value) for value in candidate.model.predict(list(splits.validation.texts))]

    by_language: dict[str, Any] = {}
    for language in sorted(set(languages)):
        indices = [i for i, value in enumerate(languages) if value == language]
        truth = [splits.validation.labels[i] for i in indices]
        baseline_metrics = calculate_classification_metrics(
            truth, [baseline_predictions[i] for i in indices]
        )
        char_metrics = calculate_classification_metrics(
            truth, [char_predictions[i] for i in indices]
        )
        by_language[language] = {
            "support": len(indices),
            "baseline_accuracy": baseline_metrics["accuracy"],
            "baseline_f1_macro": baseline_metrics["f1_macro"],
            "char_only_accuracy": char_metrics["accuracy"],
            "char_only_f1_macro": char_metrics["f1_macro"],
            "delta_f1_macro": float(char_metrics["f1_macro"])
            - float(baseline_metrics["f1_macro"]),
            "char_only_per_class": char_metrics["per_class"],
        }
    report = {
        "configuration": candidate.configuration,
        "split": "validation",
        "language_breakdown": by_language,
        "purpose": "Check whether character n-grams help languages with weaker Chapter 27 validation results; exploratory aggregate comparison only.",
        "test_used": False,
        "privacy": "Aggregate metrics only; no raw ticket text or row identifiers persisted.",
    }
    _write_json(result_path, report)
    store = output / "mlflow_store"
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{(store / 'mlflow.db').as_posix()}"
    os.environ["ACSS_MLFLOW_LOCAL_STORE"] = str(store)
    os.environ["MLFLOW_EXPERIMENT_AUTO_TRIAGE"] = EXPERIMENT_NAME
    scalar_metrics = {}
    for language, row in by_language.items():
        scalar_metrics[f"{language}_baseline_f1_macro"] = row["baseline_f1_macro"]
        scalar_metrics[f"{language}_char_only_f1_macro"] = row["char_only_f1_macro"]
        scalar_metrics[f"{language}_char_only_delta_f1_macro"] = row["delta_f1_macro"]
    with start_experiment_run(
        "auto_triage",
        run_name="chapter28-char-language-analysis",
        parameters={
            "configuration": candidate.configuration,
            "dataset_provenance": DATASET_PROVENANCE,
            "dataset_version": DATASET_VERSION,
            "split_manifest_sha256": hashlib.sha256((split_dir / "manifest.json").read_bytes()).hexdigest(),
            "validation_size": len(splits.validation.texts),
            "random_seed": 42,
        },
        tags={
            "acss.component": "classification",
            "acss.task": "multilingual_type",
            "acss.run.kind": "evaluation",
            "acss.dataset.provenance": DATASET_PROVENANCE,
            "acss.dataset.version": DATASET_VERSION,
            "acss.model.family": "LinearSVC",
            "acss.anonymizer.version": "1.0.0",
        },
    ) as run:
        log_metrics(scalar_metrics)
        log_json_artifact(report, "evaluation/character_language_analysis.json")
        report["mlflow_run_id"] = run.info.run_id
    _write_json(result_path, report)
    return report


def run(
    split_dir: Path = SPLIT_DIR,
    chapter27_dir: Path = CHAPTER27_DIR,
    language_metadata: Path = LANGUAGE_METADATA,
    output_dir: Path = OUTPUT_DIR,
) -> dict[str, Any]:
    from ai_engine.classification.baselines import (
        calculate_classification_metrics,
        evaluate_baseline,
    )
    from ai_engine.classification.data import load_generated_classification_splits
    from ai_engine.classification.error_analysis import analyze_classification_errors
    from ai_engine.classification.model_improvement import (
        build_improvement_candidates,
        select_improvement_candidate,
    )
    from ai_engine.classification.predict import load_classifier
    from ai_engine.classification.provenance import collect_code_provenance

    split_dir = split_dir.expanduser().resolve()
    chapter27_dir = chapter27_dir.expanduser().resolve()
    language_metadata = language_metadata.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if REPOSITORY_ROOT == output_dir or REPOSITORY_ROOT in output_dir.parents:
        raise ValueError("Chapter 28 output must remain outside the Git checkout")
    if output_dir.exists():
        raise FileExistsError("Chapter 28 output already exists; refusing to overwrite it")
    if not split_dir.is_dir() or not chapter27_dir.is_dir() or not language_metadata.is_file():
        raise FileNotFoundError("Required generated splits, Chapter 27 artifacts or metadata are missing")

    # Strict loader verifies immutable Chapter 27 splits. Test is held unused
    # until validation has selected one candidate.
    splits = load_generated_classification_splits(split_dir)
    saved_results = json.loads((chapter27_dir / "baseline_results.json").read_text(encoding="utf-8"))
    saved_model = load_classifier(chapter27_dir / "selected_pipeline.joblib")
    baseline_metrics, baseline_predictions = evaluate_baseline(
        saved_model, splits.validation
    )
    stored_baseline = saved_results["validation_candidates"]["LinearSVC"]["metrics"]
    reproduced = {
        key: float(baseline_metrics[key])
        for key in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted")
    }
    if any(abs(reproduced[key] - float(stored_baseline[key])) > 1e-12 for key in reproduced):
        raise ValueError("Chapter 27 validation baseline reproduction did not match stored metrics")

    candidates = build_improvement_candidates()
    output_dir.mkdir(parents=True, exist_ok=False)
    experiments: dict[str, Any] = {}
    for name, candidate in candidates.items():
        started = perf_counter()
        candidate.model.fit(list(splits.train.texts), list(splits.train.labels))
        duration = perf_counter() - started
        predictions = [str(value) for value in candidate.model.predict(list(splits.validation.texts))]
        metrics = calculate_classification_metrics(list(splits.validation.labels), predictions)
        experiments[name] = {
            "candidate": candidate,
            "predictions": predictions,
            "validation_metrics": metrics,
            "training_duration_seconds": duration,
        }

    baseline_candidate_predictions = experiments["baseline_word_balanced"]["predictions"]
    if baseline_candidate_predictions != baseline_predictions:
        raise ValueError("Rebuilt Chapter 27 baseline predictions differ from saved artifact")
    metrics_by_name = {
        name: experiment["validation_metrics"] for name, experiment in experiments.items()
    }
    selected_name = select_improvement_candidate(metrics_by_name)
    selected = candidates[selected_name]
    selected_validation_predictions = experiments[selected_name]["predictions"]

    validation_languages = _validation_languages(
        split_dir, _load_language_map(split_dir, language_metadata)
    )
    language_comparison = _language_comparison(
        splits.validation.labels,
        baseline_predictions,
        selected_validation_predictions,
        validation_languages,
        additional_predictions={
            "char_only_3_5": experiments["char_only_3_5"]["predictions"]
        },
    )
    baseline_errors = analyze_classification_errors(
        splits.validation.labels,
        baseline_predictions,
        languages=validation_languages,
        texts=splits.validation.texts,
    )
    selected_errors = analyze_classification_errors(
        splits.validation.labels,
        selected_validation_predictions,
        languages=validation_languages,
        texts=splits.validation.texts,
    )

    # The winner was selected using validation only. This is the sole final
    # evaluation of the test partition in this experiment.
    test_predictions = [str(value) for value in selected.model.predict(list(splits.test.texts))]
    test_metrics = calculate_classification_metrics(list(splits.test.labels), test_predictions)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "confusion_matrices").mkdir()
    for name, experiment in experiments.items():
        metrics = experiment["validation_metrics"]
        _write_json(
            output_dir / "confusion_matrices" / f"{name}.json",
            {"labels": metrics["labels"], "matrix": metrics["confusion_matrix"]},
        )
        _save_confusion_plot(
            output_dir / "confusion_matrices" / f"{name}.png",
            metrics["confusion_matrix"],
            metrics["labels"],
            f"Validation — {name}",
        )

    manifest_path = split_dir / "manifest.json"
    code = collect_code_provenance(REPOSITORY_ROOT)
    protocol = {
        "chapter": 28,
        "experiment": EXPERIMENT_NAME,
        "dataset_provenance": DATASET_PROVENANCE,
        "dataset_version": DATASET_VERSION,
        "license_status": "UNKNOWN / UNVERIFIED",
        "redistribution_status": "NOT APPROVED pending license verification",
        "split_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "chapter27_validation_reproduced": True,
        "chapter27_validation_metrics": reproduced,
        "split_sizes": {
            "train": len(splits.train.texts),
            "validation": len(splits.validation.texts),
            "test": len(splits.test.texts),
        },
        "selection_metric": "validation f1_macro, then validation accuracy, then declared candidate order",
        "selected_configuration": selected.configuration,
        "random_seed": 42,
        "code_version": code.code_version,
        "code_state": code.code_state,
        "working_tree_fingerprint": code.working_tree_fingerprint,
        "code_fingerprint_complete": code.fingerprint_complete,
        "code_fingerprint_scope": code.fingerprint_scope,
        "code_fingerprint_status": code.fingerprint_status,
        "test_protocol": "Test evaluated once after selection; test scores did not influence selection.",
        "privacy": "No raw examples, predictions per row, ticket IDs or source text are persisted.",
    }
    comparison = {
        name: {
            "configuration": experiment["candidate"].configuration,
            "validation_metrics": _metric_scalars(experiment["validation_metrics"]),
            "per_class": experiment["validation_metrics"]["per_class"],
            "training_duration_seconds": experiment["training_duration_seconds"],
        }
        for name, experiment in experiments.items()
    }
    validation_summary = {
        "baseline": baseline_errors,
        "selected": selected_errors,
        "selected_configuration": selected_name,
        "per_language_comparison": language_comparison,
        "most_confused_pairs_baseline": baseline_errors["most_confused_class_pairs"],
        "most_confused_pairs_selected": selected_errors["most_confused_class_pairs"],
        "problem_class_baseline": baseline_errors["per_class"]["Problem"],
        "problem_class_selected": selected_errors["per_class"]["Problem"],
    }
    final_test = {
        "selected_configuration": selected_name,
        "metrics": _metric_scalars(test_metrics),
        "per_class": test_metrics["per_class"],
        "classification_report": test_metrics["classification_report"],
        "confusion_matrix": test_metrics["confusion_matrix"],
        "labels": test_metrics["labels"],
    }

    _write_json(output_dir / "experiment_comparison.json", {
        "protocol": protocol,
        "validation_experiments": comparison,
        "selection": {"name": selected_name, "metric": "f1_macro", "split": "validation"},
        "test_final_selected_model": final_test,
    })
    _write_json(output_dir / "error_analysis.json", validation_summary)
    _write_json(output_dir / "model_configuration.json", selected.configuration)
    _write_json(output_dir / "reproducibility_metadata.json", protocol)
    _save_confusion_plot(
        output_dir / "selected_test_confusion_matrix.png",
        test_metrics["confusion_matrix"],
        test_metrics["labels"],
        f"Final test — {selected_name}",
    )
    with (output_dir / "experiment_comparison.csv").open("w", newline="", encoding="utf-8") as file:
        columns = ["experiment", "accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted", "recall_weighted", "f1_weighted", "problem_f1", "change_f1", "incident_f1", "request_f1", "training_duration_seconds"]
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for name, experiment in experiments.items():
            metrics = experiment["validation_metrics"]
            writer.writerow({
                "experiment": name,
                **_metric_scalars(metrics),
                "problem_f1": metrics["per_class"]["Problem"]["f1_score"],
                "change_f1": metrics["per_class"]["Change"]["f1_score"],
                "incident_f1": metrics["per_class"]["Incident"]["f1_score"],
                "request_f1": metrics["per_class"]["Request"]["f1_score"],
                "training_duration_seconds": experiment["training_duration_seconds"],
            })

    # FeatureUnion pipelines use a different step name than the Chapter 27
    # save helper accepts; persist the trusted complete sklearn object directly.
    joblib.dump(selected.model, output_dir / "selected_pipeline.joblib")
    restored = joblib.load(output_dir / "selected_pipeline.joblib")
    restored_predictions = [str(value) for value in restored.predict(list(splits.validation.texts))]
    if restored_predictions != selected_validation_predictions:
        raise RuntimeError("Selected model predictions changed after local serialization")

    mlflow_runs = _log_mlflow(output_dir, experiments, selected_name, test_metrics, protocol)
    comparison_document = json.loads((output_dir / "experiment_comparison.json").read_text(encoding="utf-8"))
    comparison_document["mlflow"] = {
        "experiment": EXPERIMENT_NAME,
        "tracking": "local SQLite isolated under this output directory",
        "registry_used": False,
        "run_ids": mlflow_runs,
    }
    _write_json(output_dir / "experiment_comparison.json", comparison_document)

    baseline_f1 = float(reproduced["f1_macro"])
    selected_f1 = float(experiments[selected_name]["validation_metrics"]["f1_macro"])
    print(f"Chapter 27 validation reproduced: LinearSVC macro-F1={baseline_f1:.6f}")
    print(f"Validation winner: {selected_name}; macro-F1={selected_f1:.6f}; delta={selected_f1 - baseline_f1:+.6f}")
    print(f"Selected test macro-F1: {test_metrics['f1_macro']:.6f}")
    print(f"Problem F1: baseline={baseline_errors['per_class']['Problem']['f1_score']:.6f}, selected={selected_errors['per_class']['Problem']['f1_score']:.6f}")
    print(f"Local MLflow runs: {len(mlflow_runs)}; experiment={EXPERIMENT_NAME}; registry used=False")
    print(f"Artifacts: {output_dir}")
    return comparison_document


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--chapter27-dir", type=Path, default=CHAPTER27_DIR)
    parser.add_argument("--language-metadata", type=Path, default=LANGUAGE_METADATA)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--resume-tracking",
        action="store_true",
        help="Complete the local MLflow runs from existing Chapter 28 outputs without retraining",
    )
    parser.add_argument(
        "--analyze-char-languages",
        action="store_true",
        help="Re-fit only the character baseline on train and compare language metrics on validation; never reads test",
    )
    args = parser.parse_args()
    if args.resume_tracking:
        resume_tracking(args.output_dir)
        print(f"Chapter 28 local MLflow tracking completed: {args.output_dir}")
    elif args.analyze_char_languages:
        report = analyze_character_languages(
            args.split_dir,
            args.chapter27_dir,
            args.language_metadata,
            args.output_dir,
        )
        print(f"Character n-gram language analysis written: {args.output_dir / 'character_language_analysis.json'}")
        for language, row in report["language_breakdown"].items():
            print(f"{language}: support={row['support']}, baseline_f1={row['baseline_f1_macro']:.6f}, char_f1={row['char_only_f1_macro']:.6f}, delta={row['delta_f1_macro']:+.6f}")
    else:
        run(args.split_dir, args.chapter27_dir, args.language_metadata, args.output_dir)


if __name__ == "__main__":
    main()
