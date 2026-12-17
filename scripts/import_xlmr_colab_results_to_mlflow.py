"""Import privacy-reviewed Chapter 29 Colab outputs into local MLflow only."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_DIR = Path(
    r"D:\acss\ACSS-local-experiments\multilingual_tickets_v8\transformer_ch29"
)
DEFAULT_TRACKING_DB = Path(r"D:\acss\ACSS-local-experiments\mlflow-ch29\mlflow.db")
EXPERIMENT_NAME = "acss-transformer-classification-ch29"
METRIC_NAMES = (
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "f1_weighted",
)


@contextmanager
def _isolated_tracking_environment(tracking_db: Path):
    import mlflow

    keys = (
        "MLFLOW_TRACKING_URI",
        "ACSS_MLFLOW_LOCAL_STORE",
        "MLFLOW_EXPERIMENT_AUTO_TRIAGE",
    )
    previous_environment = {key: os.environ.get(key) for key in keys}
    previous_uri = mlflow.get_tracking_uri()
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{tracking_db.as_posix()}"
    os.environ["ACSS_MLFLOW_LOCAL_STORE"] = str(tracking_db.parent)
    os.environ["MLFLOW_EXPERIMENT_AUTO_TRIAGE"] = EXPERIMENT_NAME
    try:
        yield
    finally:
        for key, value in previous_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        mlflow.set_tracking_uri(previous_uri)


def _read_results(artifact_dir: Path) -> dict[str, Any]:
    results_path = artifact_dir / "results.json"
    if not results_path.is_file():
        raise FileNotFoundError("Chapter 29 results.json is missing")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    if not isinstance(results, dict):
        raise ValueError("Chapter 29 results have an invalid structure")
    if results.get("model_identifier") != "FacebookAI/xlm-roberta-base":
        raise ValueError("Results do not identify the required xlm-roberta-base model")
    for split_name in ("validation", "test"):
        section = results.get(split_name)
        if not isinstance(section, dict) or not isinstance(
            section.get("metrics"), dict
        ):
            raise ValueError(f"{split_name} metrics are missing")
        for name in METRIC_NAMES:
            value = section["metrics"].get(name)
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ValueError(f"{split_name} metric {name} is missing or invalid")
    required = (
        "best_model",
        "training_configuration.json",
        "training_history.json",
        "validation_results.json",
        "test_results.json",
        "reproducibility_metadata.json",
        "chapter28_comparison.json",
        "test_predictions.csv",
        "test_confusion_matrix.csv",
    )
    if any(not (artifact_dir / name).exists() for name in required):
        raise FileNotFoundError(
            "One or more required Chapter 29 result artifacts are missing"
        )
    predictions_header = (
        (artifact_dir / "test_predictions.csv")
        .read_text(encoding="utf-8", errors="strict")
        .splitlines()[0]
        .split(",")
    )
    if set(predictions_header) != {
        "row_index",
        "true_label",
        "predicted_label",
        "language",
    }:
        raise ValueError("Prediction artifact contains unexpected columns")
    return results


def import_results(artifact_dir: Path, tracking_db: Path) -> str:
    artifact_dir = artifact_dir.expanduser().resolve()
    tracking_db = tracking_db.expanduser().resolve()
    if not artifact_dir.is_dir():
        raise FileNotFoundError("Chapter 29 artifact directory is missing")
    if REPOSITORY_ROOT == tracking_db or REPOSITORY_ROOT in tracking_db.parents:
        raise ValueError("Chapter 29 MLflow database must be outside the Git checkout")
    results = _read_results(artifact_dir)

    tracking_db.parent.mkdir(parents=True, exist_ok=True)
    if str(REPOSITORY_ROOT) not in sys.path:
        sys.path.insert(0, str(REPOSITORY_ROOT))
    from mlops.mlflow.tracking import (
        configure_tracking,
        log_artifact,
        log_json_artifact,
        log_metrics,
        start_experiment_run,
    )

    with _isolated_tracking_environment(tracking_db):
        configured_uri = configure_tracking()
        if not configured_uri.startswith("sqlite:"):
            raise RuntimeError(
                "Refusing to log Chapter 29 results to a remote MLflow server"
            )

        config = results["configuration"]
        dataset = results["dataset"]
        reproducibility = results["reproducibility"]
        parameters = {
            "model_identifier": results["model_identifier"],
            "batch_size": config["batch_size"],
            "gradient_accumulation_steps": config["gradient_accumulation_steps"],
            "max_epochs": config["max_epochs"],
            "learning_rate": config["learning_rate"],
            "weight_decay": config["weight_decay"],
            "max_sequence_length": config["max_sequence_length"],
            "seed": config["seed"],
            "early_stopping_patience": config["early_stopping_patience"],
            "optimizer": config["optimizer"],
            "scheduler": config["scheduler"],
            "gradient_checkpointing": config["gradient_checkpointing"],
            "dataloader_num_workers": config["dataloader_num_workers"],
            "anonymizer_version": "1.0.0",
            "dataset_provenance": dataset["provenance"],
            "dataset_version": dataset["version"],
            "train_size": dataset["split_sizes"]["train"],
            "validation_size": dataset["split_sizes"]["validation"],
            "test_size": dataset["split_sizes"]["test"],
            "code_version": reproducibility.get("code_version", "unavailable"),
            "code_state": reproducibility.get("code_state", "unavailable"),
        }
        tags = {
            "acss.component": "classification",
            "acss.task": "multilingual_type",
            "acss.run.kind": "training",
            "acss.dataset.provenance": str(dataset["provenance"]),
            "acss.dataset.version": str(dataset["version"]),
            "acss.model.family": "xlm-roberta-base",
            "acss.anonymizer.version": "1.0.0",
            "acss.code.state": str(reproducibility.get("code_state", "unavailable")),
            "acss.code.version": str(
                reproducibility.get("code_version", "unavailable")
            ),
        }
        with start_experiment_run(
            "auto_triage",
            run_name="xlmr-base-chapter29-colab",
            parameters=parameters,
            tags=tags,
        ) as run:
            for split_name in ("validation", "test"):
                metrics = results[split_name]["metrics"]
                log_metrics(
                    {
                        f"{split_name}_{name}": float(metrics[name])
                        for name in METRIC_NAMES
                    }
                )
                report = results[split_name].get("classification_report", {})
                class_metrics = {}
                for label in ("Change", "Incident", "Problem", "Request"):
                    values = report.get(label, {})
                    for source_name, metric_name in (
                        ("precision", "precision"),
                        ("recall", "recall"),
                        ("f1-score", "f1"),
                    ):
                        if source_name in values:
                            class_metrics[f"{split_name}_{label}_{metric_name}"] = (
                                float(values[source_name])
                            )
                if class_metrics:
                    log_metrics(class_metrics)
                language_metrics = results[split_name].get("per_language", {})
                for index, language in enumerate(sorted(language_metrics)):
                    values = language_metrics[language]
                    per_language_metrics = {
                        f"{split_name}_language_{index}_accuracy": float(
                            values["accuracy"]
                        ),
                        f"{split_name}_language_{index}_support": float(
                            values["support"]
                        ),
                    }
                    if values.get("macro_f1") is not None:
                        per_language_metrics[
                            f"{split_name}_language_{index}_macro_f1"
                        ] = float(values["macro_f1"])
                    log_metrics(per_language_metrics)
            log_metrics(
                {
                    "best_validation_macro_f1": float(
                        results["training"]["best_validation_macro_f1"]
                    ),
                    "model_size_bytes": float(
                        results["artifact_metrics"]["model_size_bytes"]
                    ),
                    "test_inference_latency_ms_per_sample": float(
                        results["artifact_metrics"][
                            "test_inference_latency_ms_per_sample"
                        ]
                    ),
                }
            )
            history = json.loads(
                (artifact_dir / "training_history.json").read_text(encoding="utf-8")
            )
            for row in history:
                step = (
                    int(float(row["epoch"])) if row.get("epoch") is not None else None
                )
                epoch_metrics = {
                    key.removeprefix("eval_"): float(value)
                    for key, value in row.items()
                    if key.startswith("eval_")
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                }
                if epoch_metrics:
                    log_metrics(
                        {
                            f"validation_epoch_{key}": value
                            for key, value in epoch_metrics.items()
                        },
                        step=step,
                    )
            for name in (
                "training_configuration.json",
                "training_history.json",
                "validation_results.json",
                "test_results.json",
                "reproducibility_metadata.json",
                "chapter28_comparison.json",
            ):
                log_artifact(str(artifact_dir / name), artifact_path="reports")
            log_artifact(
                str(artifact_dir / "test_predictions.csv"), artifact_path="reports"
            )
            log_artifact(
                str(artifact_dir / "test_confusion_matrix.csv"), artifact_path="reports"
            )
            log_artifact(str(artifact_dir / "best_model"), artifact_path="best_model")
            log_json_artifact(
                {
                    "tracking_uri": configured_uri,
                    "experiment": EXPERIMENT_NAME,
                    "model_identifier": results["model_identifier"],
                    "run_id": run.info.run_id,
                    "registry_used": False,
                    "remote_tracking_used": False,
                },
                "import_metadata.json",
            )
            return run.info.run_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--tracking-db", type=Path, default=DEFAULT_TRACKING_DB)
    args = parser.parse_args()
    run_id = import_results(args.artifact_dir, args.tracking_db)
    print(f"Imported Chapter 29 run into local MLflow: {run_id}")
    print(f"Experiment: {EXPERIMENT_NAME}")


if __name__ == "__main__":
    main()
