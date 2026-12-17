"""Train and compare local ACSS text baselines on verified generated splits.

Only aggregate metrics, configuration and one selected model are written. The
script is intentionally offline and directs MLflow to a SQLite store under the
external output directory, never to a configured remote tracking server.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any

import pandas as pd
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))

DEFAULT_BASE = Path(r"D:\acss\ACSS-local-experiments\multilingual_tickets_v8")
DEFAULT_SPLIT_DIR = DEFAULT_BASE / "splits"
DEFAULT_LANGUAGE_METADATA = REPOSITORY_ROOT / "data" / "processed" / "multilingual_tickets_model_ready.csv"
DEFAULT_OUTPUT_DIR = DEFAULT_BASE / "baseline_models"
DATASET_VERSION = "kaggle-v8-derived-splits-v1"
DATASET_PROVENANCE = "project-owner-approved-internal-academic-experiment"


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _load_language_mapping(split_dir: Path, metadata_path: Path) -> dict[str, str]:
    """Validate a private ID/type join while loading no text column."""
    metadata = pd.read_csv(
        metadata_path,
        usecols=["ticket_id", "type", "language"],
        dtype="string",
        keep_default_na=False,
        encoding="utf-8",
    )
    if metadata["ticket_id"].eq("").any() or metadata["ticket_id"].duplicated().any():
        raise ValueError("Language metadata IDs are empty or duplicated")
    if metadata["language"].eq("").any():
        raise ValueError("Language metadata contains missing language values")

    split_frames = {
        name: pd.read_csv(
            split_dir / f"{name}.csv",
            usecols=["ticket_id", "type"],
            dtype="string",
            keep_default_na=False,
            encoding="utf-8",
        )
        for name in ("train", "validation", "test")
    }
    split_rows = pd.concat(split_frames.values(), ignore_index=True)
    if split_rows["ticket_id"].duplicated().any():
        raise ValueError("Generated split IDs are not globally unique")
    joined = split_rows.merge(
        metadata,
        on="ticket_id",
        how="left",
        suffixes=("_split", "_metadata"),
        validate="one_to_one",
        indicator=True,
    )
    if (
        len(joined) != len(split_rows)
        or not joined["_merge"].eq("both").all()
        or not joined["type_split"].eq(joined["type_metadata"]).all()
    ):
        raise ValueError("Language metadata does not match split IDs and labels")
    return dict(zip(joined["ticket_id"].astype(str), joined["language"].astype(str), strict=True))


def _split_language_values(split_dir: Path, language_by_id: dict[str, str], name: str) -> list[str]:
    frame = pd.read_csv(
        split_dir / f"{name}.csv",
        usecols=["ticket_id"],
        dtype="string",
        keep_default_na=False,
        encoding="utf-8",
    )
    try:
        return [language_by_id[str(ticket_id)] for ticket_id in frame["ticket_id"]]
    except KeyError:
        raise ValueError("A split ID is missing from validated language metadata") from None


def _metric_scalars(metrics: dict[str, Any]) -> dict[str, float]:
    names = (
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    )
    return {name: float(metrics[name]) for name in names}


def _evaluate_by_language(
    labels: tuple[str, ...], predictions: list[str], languages: list[str]
) -> dict[str, Any]:
    from ai_engine.classification.baselines import calculate_classification_metrics

    if not (len(labels) == len(predictions) == len(languages)):
        raise ValueError("Language grouping does not align with evaluation rows")
    result: dict[str, Any] = {}
    for language in sorted(set(languages)):
        indices = [index for index, value in enumerate(languages) if value == language]
        language_metrics = calculate_classification_metrics(
            [labels[index] for index in indices],
            [predictions[index] for index in indices],
        )
        result[language] = {
            "support": len(indices),
            "metrics": _metric_scalars(language_metrics),
        }
    return result


def _configure_isolated_mlflow(output_dir: Path) -> None:
    store = output_dir / "mlflow_store"
    database = (store / "mlflow.db").as_posix()
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{database}"
    os.environ["ACSS_MLFLOW_LOCAL_STORE"] = str(store)
    os.environ["MLFLOW_EXPERIMENT_AUTO_TRIAGE"] = "acss-auto-triage"


def _log_mlflow_runs(
    output_dir: Path,
    candidates: dict[str, Any],
    selected_name: str,
    selected_test_metrics: dict[str, Any],
    protocol: dict[str, Any],
) -> tuple[dict[str, str], str | None]:
    """Log aggregate-only runs to an isolated local SQLite tracking store."""
    from ai_engine.classification.baselines import BASELINE_ORDER
    from mlops.mlflow.tracking import (
        log_json_artifact,
        log_metrics,
        log_sklearn_model,
        start_experiment_run,
    )

    _configure_isolated_mlflow(output_dir)
    run_ids: dict[str, str] = {}
    model_error: str | None = None
    for name in BASELINE_ORDER:
        candidate = candidates[name]
        params = {
            "estimator": name,
            "estimator_configuration": candidate.model.named_steps["classifier"].get_params(deep=False),
            "tfidf_configuration": protocol["tfidf_configuration"],
            "anonymizer_version": candidate.model.named_steps["pii"].version,
            "dataset_provenance": DATASET_PROVENANCE,
            "dataset_version": DATASET_VERSION,
            "dataset_size": protocol["dataset_size"],
            "train_size": protocol["split_sizes"]["train"],
            "validation_size": protocol["split_sizes"]["validation"],
            "test_size": protocol["split_sizes"]["test"],
            "random_seed": protocol["random_seed"],
            "training_duration_seconds": candidate.duration_seconds,
        }
        tags = {
            "acss.component": "classification",
            "acss.task": "multilingual_type",
            "acss.run.kind": "training",
            "acss.dataset.provenance": DATASET_PROVENANCE,
            "acss.dataset.version": DATASET_VERSION,
            "acss.model.family": name,
            "acss.anonymizer.version": candidate.model.named_steps["pii"].version,
            "acss.selection.selected": str(name == selected_name).lower(),
            "acss.selection.metric": "validation_f1_macro",
            "acss.code.version": protocol["code_version"],
            "acss.code.state": protocol["code_state"],
            "acss.dataset.fingerprint": protocol["split_manifest_sha256"],
        }
        with start_experiment_run(
            "auto_triage",
            run_name=f"chapter27-{name.lower()}-{DATASET_VERSION}",
            parameters=params,
            tags=tags,
        ) as run:
            run_ids[name] = run.info.run_id
            validation_metrics = candidate.validation_metrics
            log_metrics(
                {f"validation_{key}": value for key, value in _metric_scalars(validation_metrics).items()}
            )
            log_json_artifact(
                {
                    "dataset_provenance": DATASET_PROVENANCE,
                    "dataset_version": DATASET_VERSION,
                    "split": "validation",
                    "metrics": _metric_scalars(validation_metrics),
                    "per_class": validation_metrics["per_class"],
                    "classification_report": validation_metrics["classification_report"],
                    "confusion_matrix": validation_metrics["confusion_matrix"],
                    "labels": validation_metrics["labels"],
                },
                "evaluation/validation_report.json",
            )
            if name == selected_name:
                log_metrics(
                    {f"test_{key}": value for key, value in _metric_scalars(selected_test_metrics).items()}
                )
                log_json_artifact(
                    {
                        "dataset_provenance": DATASET_PROVENANCE,
                        "dataset_version": DATASET_VERSION,
                        "split": "test",
                        "metrics": _metric_scalars(selected_test_metrics),
                        "per_class": selected_test_metrics["per_class"],
                        "classification_report": selected_test_metrics["classification_report"],
                        "confusion_matrix": selected_test_metrics["confusion_matrix"],
                        "labels": selected_test_metrics["labels"],
                    },
                    "evaluation/test_report.json",
                )
                log_json_artifact(protocol, "configuration/protocol.json")
                anonymizer = candidate.model.named_steps["pii"]
                try:
                    log_sklearn_model(
                        candidate.model,
                        serialization_format="skops",
                        skops_trusted_types=[
                            f"{type(anonymizer).__module__}.{type(anonymizer).__qualname__}"
                        ],
                    )
                except Exception as exc:  # Local aggregate results remain available.
                    model_error = type(exc).__name__
    return run_ids, model_error


def run(output_dir: Path, split_dir: Path, language_metadata: Path, max_features: int) -> dict[str, Any]:
    from ai_engine.classification.baselines import (
        BASELINE_ORDER,
        evaluate_baseline,
        fit_baseline_candidates,
        select_baseline,
    )
    from ai_engine.classification.data import load_generated_classification_splits
    from ai_engine.classification.predict import save_classifier
    from ai_engine.classification.preprocessing import TfidfSvmConfig
    from ai_engine.classification.provenance import collect_code_provenance

    output_dir = output_dir.expanduser().resolve()
    split_dir = split_dir.expanduser().resolve()
    language_metadata = language_metadata.expanduser().resolve()
    if output_dir == REPOSITORY_ROOT or REPOSITORY_ROOT in output_dir.parents:
        raise ValueError("Output directory must be outside the repository")
    if output_dir.exists():
        raise FileExistsError("Output directory already exists; refusing to overwrite it")
    if not split_dir.is_dir() or not language_metadata.is_file():
        raise FileNotFoundError("Generated splits or validated language metadata are unavailable")

    splits = load_generated_classification_splits(split_dir)
    language_by_id = _load_language_mapping(split_dir, language_metadata)
    config = TfidfSvmConfig(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
        max_df=1.0,
        sublinear_tf=True,
        class_weight="balanced",
        c=1.0,
        random_state=42,
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    candidates = fit_baseline_candidates(splits.train, splits.validation, config=config)
    selected = select_baseline(candidates)
    test_metrics, test_predictions = evaluate_baseline(selected.model, splits.test)
    test_language_values = _split_language_values(split_dir, language_by_id, "test")
    per_language_test = _evaluate_by_language(
        splits.test.labels, test_predictions, test_language_values
    )

    manifest_path = split_dir / "manifest.json"
    manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    code = collect_code_provenance(REPOSITORY_ROOT)
    protocol = {
        "experiment": "acss-auto-triage",
        "dataset_provenance": DATASET_PROVENANCE,
        "dataset_version": DATASET_VERSION,
        "dataset_license": "UNKNOWN / UNVERIFIED",
        "redistribution": "NOT APPROVED pending license verification",
        "dataset_size": len(splits.train.texts) + len(splits.validation.texts) + len(splits.test.texts),
        "split_sizes": {
            "train": len(splits.train.texts),
            "validation": len(splits.validation.texts),
            "test": len(splits.test.texts),
        },
        "random_seed": 42,
        "split_manifest_sha256": manifest_digest,
        "model_ready_sha256": hashlib.sha256((DEFAULT_BASE / "model_ready.csv").read_bytes()).hexdigest(),
        "tfidf_configuration": {
            **config.to_dict(),
            "norm": "l2",
            "lowercase": True,
        },
        "anonymizer_version": "1.0.0",
        "selection_rule": "maximum validation macro-F1, then validation accuracy, then preference LinearSVC > LogisticRegression > MultinomialNB > DummyClassifier",
        "selected_estimator": selected.name,
        "code_version": code.code_version,
        "code_state": code.code_state,
        "working_tree_fingerprint": code.working_tree_fingerprint,
        "code_fingerprint_complete": code.fingerprint_complete,
        "code_fingerprint_scope": code.fingerprint_scope,
        "code_fingerprint_status": code.fingerprint_status,
        "randomness_note": "The split seed is 42. TF-IDF is deterministic; classifier random_state is 42 where applicable. DummyClassifier and MultinomialNB have no stochastic fitting step.",
        "test_protocol": "Test partition evaluated once, after candidate selection; not used for model or hyperparameter selection.",
    }

    validation_summary: dict[str, Any] = {}
    for name in BASELINE_ORDER:
        candidate = candidates[name]
        validation_summary[name] = {
            "metrics": _metric_scalars(candidate.validation_metrics),
            "per_class": candidate.validation_metrics["per_class"],
            "classification_report": candidate.validation_metrics["classification_report"],
            "confusion_matrix": candidate.validation_metrics["confusion_matrix"],
            "training_duration_seconds": candidate.duration_seconds,
            "estimator_parameters": candidate.model.named_steps["classifier"].get_params(deep=False),
        }
    results = {
        "protocol": protocol,
        "validation_candidates": validation_summary,
        "selection": {
            "estimator": selected.name,
            "rule": protocol["selection_rule"],
            "selected_by_validation_only": True,
        },
        "test_selected_model": {
            "metrics": _metric_scalars(test_metrics),
            "per_class": test_metrics["per_class"],
            "classification_report": test_metrics["classification_report"],
            "confusion_matrix": test_metrics["confusion_matrix"],
            "language_metrics": per_language_test,
        },
        "language_join": {
            "method": "ticket_id one-to-one join with exact type agreement",
            "validated_rows": len(language_by_id),
            "metadata_file": "data/processed/multilingual_tickets_model_ready.csv (ticket_id, type, language columns only)",
            "language_stratification": "not used for training or selection; supplementary test reporting only",
        },
        "mlflow": {"tracking_uri": "isolated local SQLite under output directory", "registry_used": False},
    }

    # All experiment products remain outside the Git repository.
    _write_json(output_dir / "baseline_results.json", results)
    with (output_dir / "validation_summary.csv").open("w", newline="", encoding="utf-8") as file:
        fieldnames = ["estimator", "accuracy", "precision_macro", "recall_macro", "f1_macro", "precision_weighted", "recall_weighted", "f1_weighted", "training_duration_seconds"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for name in BASELINE_ORDER:
            row = {"estimator": name, **_metric_scalars(candidates[name].validation_metrics), "training_duration_seconds": candidates[name].duration_seconds}
            writer.writerow(row)
    save_classifier(selected.model, output_dir / "selected_pipeline.joblib")
    _write_json(
        output_dir / "selected_model_metadata.json",
        {
            "estimator": selected.name,
            "anonymizer_version": selected.model.named_steps["pii"].version,
            "labels": list(selected.model.named_steps["classifier"].classes_),
            "dataset_provenance": DATASET_PROVENANCE,
            "dataset_version": DATASET_VERSION,
            "license_status": "UNKNOWN / UNVERIFIED",
            "redistribution_status": "NOT APPROVED pending license verification",
        },
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    matrix = np.asarray(test_metrics["confusion_matrix"])
    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set(
        xticks=range(len(test_metrics["labels"])),
        yticks=range(len(test_metrics["labels"])),
        xticklabels=test_metrics["labels"],
        yticklabels=test_metrics["labels"],
        xlabel="Prédiction",
        ylabel="Vérité terrain",
        title=f"Confusion matrix — {selected.name} (test)",
    )
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, str(int(matrix[row, column])), ha="center", va="center")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_dir / "test_confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Runs are isolated locally. No DagsHub or remote credentials are used.
    run_ids: dict[str, str] = {}
    mlflow_error: str | None = None
    try:
        run_ids, model_error = _log_mlflow_runs(
            output_dir, candidates, selected.name, test_metrics, protocol
        )
        results["mlflow"]["run_ids"] = run_ids
        results["mlflow"]["model_artifact_error_type"] = model_error
        results["mlflow"]["model_artifact_logged"] = model_error is None
    except Exception as exc:
        mlflow_error = type(exc).__name__
        results["mlflow"]["error_type"] = mlflow_error
        results["mlflow"]["model_artifact_logged"] = False
    _write_json(output_dir / "baseline_results.json", results)

    print(f"Validated split rows: {protocol['dataset_size']} (train={len(splits.train.texts)}, validation={len(splits.validation.texts)}, test={len(splits.test.texts)})")
    print(f"Selected by validation macro-F1: {selected.name}")
    print("Data provenance: approved local academic experiment; metrics are not production quality evidence.")
    print("Test metrics:")
    for key, value in _metric_scalars(test_metrics).items():
        print(f"  {key}: {value:.6f}")
    print(f"Outputs: {output_dir}")
    if mlflow_error:
        print(f"MLflow local tracking failed ({mlflow_error}); local results and model were saved.")
    elif results["mlflow"].get("model_artifact_error_type"):
        print(f"MLflow runs logged; model artifact logging failed ({results['mlflow']['model_artifact_error_type']}).")
    else:
        print(f"MLflow local runs: {len(run_ids)}; selected model artifact logged locally.")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--language-metadata", type=Path, default=DEFAULT_LANGUAGE_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-features", type=int, default=50_000)
    args = parser.parse_args()
    if args.max_features < 1:
        parser.error("--max-features must be positive")
    run(args.output_dir, args.split_dir, args.language_metadata, args.max_features)


if __name__ == "__main__":
    main()
