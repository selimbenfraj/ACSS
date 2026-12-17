from __future__ import annotations

import json

import mlflow

from scripts.import_xlmr_colab_results_to_mlflow import (
    EXPERIMENT_NAME,
    import_results,
)


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_colab_results_import_uses_isolated_local_tracking_and_no_registry(
    tmp_path, monkeypatch
):
    output = tmp_path / "colab-output"
    output.mkdir()
    (output / "best_model").mkdir()
    (output / "best_model" / "model.safetensors").write_bytes(b"synthetic-weights")
    for filename in (
        "training_configuration.json",
        "training_history.json",
        "validation_results.json",
        "test_results.json",
        "reproducibility_metadata.json",
        "chapter28_comparison.json",
        "test_confusion_matrix.csv",
    ):
        (output / filename).write_text("{}", encoding="utf-8")
    (output / "test_predictions.csv").write_text(
        "row_index,true_label,predicted_label,language\n0,Change,Change,en\n",
        encoding="utf-8",
    )
    _write_json(
        output / "training_history.json",
        [{"epoch": 1.0, "eval_f1_macro": 0.75, "eval_accuracy": 0.75}],
    )
    metrics = {
        "accuracy": 0.75,
        "precision_macro": 0.75,
        "recall_macro": 0.75,
        "f1_macro": 0.75,
        "f1_weighted": 0.75,
    }
    results = {
        "model_identifier": "FacebookAI/xlm-roberta-base",
        "configuration": {
            "batch_size": 2,
            "gradient_accumulation_steps": 8,
            "max_epochs": 5,
            "learning_rate": 2e-5,
            "weight_decay": 0.01,
            "max_sequence_length": 256,
            "seed": 42,
            "early_stopping_patience": 2,
            "optimizer": "adamw_torch",
            "scheduler": "linear",
            "gradient_checkpointing": True,
            "dataloader_num_workers": 2,
        },
        "dataset": {
            "provenance": "synthetic-test-fixture",
            "version": "synthetic-v1",
            "split_sizes": {"train": 8, "validation": 4, "test": 4},
        },
        "reproducibility": {
            "code_version": "synthetic-revision",
            "code_state": "clean",
        },
        "validation": {
            "metrics": metrics,
            "classification_report": {
                label: {"precision": 0.75, "recall": 0.75, "f1-score": 0.75}
                for label in ("Change", "Incident", "Problem", "Request")
            },
            "per_language": {"en": {"accuracy": 0.75, "support": 4, "macro_f1": 0.75}},
        },
        "test": {
            "metrics": metrics,
            "classification_report": {
                label: {"precision": 0.75, "recall": 0.75, "f1-score": 0.75}
                for label in ("Change", "Incident", "Problem", "Request")
            },
            "per_language": {"fr": {"accuracy": 0.75, "support": 4, "macro_f1": None}},
        },
        "training": {"best_validation_macro_f1": 0.75},
        "artifact_metrics": {
            "model_size_bytes": 17,
            "test_inference_latency_ms_per_sample": 3.0,
        },
    }
    _write_json(output / "results.json", results)

    database = tmp_path / "mlflow-isolated" / "tracking.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://must-not-be-used.invalid")
    run_id = import_results(output, database)
    assert run_id
    assert mlflow.get_tracking_uri() != f"sqlite:///{database.as_posix()}"
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{database.as_posix()}")
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    run = client.get_run(run_id)
    assert experiment is not None and run.info.experiment_id == experiment.experiment_id
    assert run.data.params["model_identifier"] == "FacebookAI/xlm-roberta-base"
    assert run.data.tags["acss.dataset.provenance"] == "synthetic-test-fixture"
    assert run.data.metrics["test_f1_macro"] == 0.75
    assert run.data.metrics["test_Problem_f1"] == 0.75
    assert run.data.metrics["test_language_0_accuracy"] == 0.75
    assert run.data.tags.get("mlflow.runName") == "xlmr-base-chapter29-colab"
    assert not list(client.search_registered_models())
