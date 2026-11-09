from types import SimpleNamespace

import pytest
pytest.importorskip("mlflow")
import mlflow
from mlflow import MlflowClient

from mlops.pipelines import xlmr_mlflow_adapter as adapter


def _metadata():
    return adapter.XLMRTrainingMetadata(
        model_identifier="FacebookAI/xlm-roberta-base",
        dataset_version="multilingual_type_validation_v1",
        learning_rate=2e-5,
        batch_size=16,
        epochs=3,
        max_sequence_length=256,
        optimizer="AdamW",
        training_configuration={"seed": 42, "weight_decay": 0.01},
        evaluation_configuration={"split": "validation", "label_column": "type"},
        label_mapping={"0": "Incident", "1": "Request"},
    )


def test_xlmr_adapter_logs_supplied_evaluation_and_registers_only_when_requested(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("ACSS_MLFLOW_LOCAL_STORE", str(tmp_path))
    monkeypatch.setenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    )
    monkeypatch.setenv("MLFLOW_EXPERIMENT_AUTO_TRIAGE", "test-xlmr-adapter")
    calls = {}

    def fake_log_transformers_model(model, **kwargs):
        calls["model"] = model
        calls["transformers_options"] = kwargs
        return SimpleNamespace(model_id="m-xlmr-test")

    def fake_register_run_model(run_id, model_name, *, minimums):
        calls["registration"] = (run_id, model_name, dict(minimums))
        return 7

    monkeypatch.setattr(adapter, "log_transformers_model", fake_log_transformers_model)
    monkeypatch.setattr(adapter, "register_run_model", fake_register_run_model)

    result = adapter.log_xlmr_training_result(
        trained_model={"model": object(), "tokenizer": object()},
        metadata=_metadata(),
        evaluation_metrics={
            "accuracy": 0.88,
            "precision_macro": 0.87,
            "recall_macro": 0.86,
            "f1_macro": 0.865,
            "f1_weighted": 0.88,
        },
        classification_report={"macro avg": {"f1-score": 0.865}},
        confusion_matrix=[[10, 1], [2, 9]],
        training_duration_seconds=12.5,
        registered_model_name="acss-xlmr-classifier",
        registration_minimums={"f1_macro": 0.8},
    )

    assert result.logged_model_id == "m-xlmr-test"
    assert result.registered_model_version == 7
    assert calls["transformers_options"]["task"] == "text-classification"
    assert calls["registration"] == (
        result.run_id,
        "acss-xlmr-classifier",
        {"f1_macro": 0.8},
    )
    run = MlflowClient().get_run(result.run_id)
    assert run.data.params["model_identifier"] == "FacebookAI/xlm-roberta-base"
    assert run.data.params["dataset_version"] == "multilingual_type_validation_v1"
    assert run.data.metrics["f1_macro"] == 0.865
    assert run.data.metrics["training_duration_seconds"] == 12.5
    artifact_paths = {
        artifact.path
        for directory in ("evaluation", "training", "metadata")
        for artifact in MlflowClient().list_artifacts(result.run_id, directory)
    }
    assert {
        "evaluation/classification_report.json",
        "evaluation/confusion_matrix.json",
        "evaluation/evaluation_configuration.json",
        "training/training_configuration.json",
        "metadata/label_mapping.json",
    }.issubset(artifact_paths)


def test_xlmr_adapter_requires_real_complete_metrics():
    with pytest.raises(ValueError, match="Missing evaluation metrics"):
        adapter.log_xlmr_training_result(
            trained_model=object(),
            metadata=_metadata(),
            evaluation_metrics={"accuracy": 0.9},
            classification_report={"macro avg": {}},
            confusion_matrix=[[1]],
            training_duration_seconds=1.0,
        )


def test_xlmr_adapter_requires_explicit_thresholds_for_registry_registration():
    with pytest.raises(ValueError, match="Provide both"):
        adapter.log_xlmr_training_result(
            trained_model=object(),
            metadata=_metadata(),
            evaluation_metrics={
                "accuracy": 0.9,
                "precision_macro": 0.9,
                "recall_macro": 0.9,
                "f1_macro": 0.9,
                "f1_weighted": 0.9,
            },
            classification_report={"macro avg": {"f1-score": 0.9}},
            confusion_matrix=[[1]],
            training_duration_seconds=1.0,
            registered_model_name="acss-xlmr",
        )
