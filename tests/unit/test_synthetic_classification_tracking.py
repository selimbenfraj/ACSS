import json
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import mlflow
from mlflow import MlflowClient
import pytest

from ai_engine.classification.data import TextClassificationSplit
from ai_engine.classification.provenance import classification_dataset_fingerprint
from mlops.mlflow.config import get_config
from scripts.track_synthetic_classification import (
    ClassificationWorkflowError,
    ESTIMATORS,
    SPLIT_CONFIGURATION,
    SYNTHETIC_MODEL_NAME,
    _select_estimator,
    register_selected_synthetic_run,
    track_synthetic_comparison,
)
import scripts.track_synthetic_classification as tracking_workflow
from scripts.synthetic_classification_baseline import create_synthetic_splits


def test_model_selection_uses_validation_only_with_deterministic_tiebreak():
    tied = {
        name: SimpleNamespace(validation_metrics={"f1_macro": 0.9, "accuracy": 0.9})
        for name in ESTIMATORS
    }
    assert _select_estimator(tied) == "LinearSVC"

    validation_winner = {
        "LinearSVC": SimpleNamespace(
            validation_metrics={"f1_macro": 0.8, "accuracy": 0.7},
            test_metrics={"f1_macro": 0.0, "accuracy": 0.0},
        ),
        "LogisticRegression": SimpleNamespace(
            validation_metrics={"f1_macro": 0.7, "accuracy": 1.0},
            test_metrics={"f1_macro": 1.0, "accuracy": 1.0},
        ),
    }
    assert _select_estimator(validation_winner) == "LinearSVC"


def test_synthetic_tracking_logs_safe_runs_and_aggregate_artifacts(
    monkeypatch, tmp_path
):
    database = tmp_path / "mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{database.as_posix()}")
    monkeypatch.setenv("ACSS_MLFLOW_LOCAL_STORE", str(tmp_path))
    monkeypatch.setenv("MLFLOW_EXPERIMENT_AUTO_TRIAGE", "test-synthetic-auto-triage")

    result = track_synthetic_comparison()

    assert result["workflow_status"] == "completed"
    assert result["experiment"] == "test-synthetic-auto-triage"
    assert set(result["run_ids"]) == set(ESTIMATORS)
    assert result["selected_run_id"] == result["run_ids"][result["selected_estimator"]]
    assert result["dataset_fingerprint"].startswith("sha256:")
    splits = create_synthetic_splits()
    expected_fingerprint = classification_dataset_fingerprint(
        {
            name: TextClassificationSplit(split.texts, split.labels)
            for name, split in splits.items()
        },
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
    )
    assert result["dataset_fingerprint"] == expected_fingerprint
    assert result["registry_used"] is False
    assert result["model_artifact_logged"] is True
    client = MlflowClient(tracking_uri=get_config().tracking_uri)
    experiment = client.get_experiment_by_name(result["experiment"])
    assert experiment is not None

    for estimator, run_id in result["run_ids"].items():
        run = client.get_run(run_id)
        assert run.info.experiment_id == experiment.experiment_id
        assert run.data.params["estimator"] == estimator
        assert run.data.params["dataset_size"] == "48"
        assert run.data.params["dataset_fingerprint"] == result["dataset_fingerprint"]
        assert run.data.params["train_size"] == "24"
        assert run.data.params["validation_size"] == "12"
        assert run.data.params["test_size"] == "12"
        assert json.loads(run.data.params["tfidf_configuration"])["min_df"] == 1
        assert run.data.tags["acss.component"] == "classification"
        assert run.data.tags["acss.task"] == "multilingual_type"
        assert run.data.tags["acss.run.kind"] == "training"
        assert run.data.tags["acss.dataset.provenance"] == "synthetic"
        assert run.data.tags["acss.dataset.version"] == "synthetic-v1"
        assert run.data.tags["acss.model.family"] == estimator
        assert run.data.tags["acss.anonymizer.version"] == "1.0.0"
        assert run.data.tags["acss.dataset.fingerprint"] == result["dataset_fingerprint"]
        assert run.data.tags["acss.selection.selected"] == str(
            estimator == result["selected_estimator"]
        ).lower()
        assert run.data.tags["acss.selection.estimator"] == result["selected_estimator"]
        assert run.data.tags["acss.selection.metric"] == "f1_macro"
        assert run.data.tags["acss.selection.run_id"] == result["selected_run_id"]
        assert run.data.tags["acss.code.fingerprint"] == (
            result["working_tree_fingerprint"] or "unavailable"
        )
        assert run.data.tags["acss.code.fingerprint.complete"] in {"true", "false"}
        assert run.data.tags["acss.code.fingerprint.complete"] == str(
            result["code_fingerprint_complete"]
        ).lower()
        assert run.data.tags["acss.code.fingerprint.scope"] == result[
            "code_fingerprint_scope"
        ]
        assert run.data.tags["acss.code.fingerprint.status"] == result[
            "code_fingerprint_status"
        ]
        assert run.data.tags["acss.code.state"] in {
            "working-tree-modified",
            "clean",
        }
        if run.data.tags["acss.code.state"] == "working-tree-modified":
            assert run.data.tags["acss.code.version"].endswith("+dirty")

        for name, value in result["validation_metrics"][estimator].items():
            assert run.data.metrics[name] == value
            assert run.data.metrics[f"validation_{name}"] == value

        expected_artifacts = {"configuration", "evaluation"}
        assert {item.path for item in client.list_artifacts(run_id)} == expected_artifacts
        protocol_path = client.download_artifacts(
            run_id, "configuration/classification_protocol.json"
        )
        protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
        assert protocol["run_id"] == run_id
        assert protocol["working_tree_fingerprint"] == result["working_tree_fingerprint"]
        assert protocol["code_fingerprint_complete"] == result[
            "code_fingerprint_complete"
        ]
        assert protocol["code_fingerprint_scope"] == result["code_fingerprint_scope"]
        assert protocol["code_fingerprint_status"] == result["code_fingerprint_status"]
        reproducibility = protocol["reproducibility"]
        assert reproducibility["dataset_fingerprint"] == result["dataset_fingerprint"]
        assert reproducibility["fingerprint_scope"] == [
            "train",
            "validation",
            "test",
        ]
        assert reproducibility["split_configuration"] == SPLIT_CONFIGURATION
        assert reproducibility["candidate_model_families"] == list(ESTIMATORS)
        assert reproducibility["selection"]["selected_estimator"] == result["selected_estimator"]
        assert reproducibility["selection"]["is_selected"] == (
            estimator == result["selected_estimator"]
        )
        assert reproducibility["selection"]["selection_split"] == "validation"
        assert reproducibility["selection"]["test_metrics_used"] is False
        assert reproducibility["selection"]["selected_run_id"] == result[
            "selected_run_id"
        ]
        assert protocol["runtime"]["python_version"]
        assert "package_versions" in protocol["runtime"]
        assert "synthpiiuser" not in json.dumps(protocol)
        assert "SECRET" not in json.dumps(protocol)
        validation_report_path = client.download_artifacts(
            run_id, "evaluation/validation_report.json"
        )
        validation_report = json.loads(
            Path(validation_report_path).read_text(encoding="utf-8")
        )
        assert validation_report["dataset_provenance"] == "synthetic"
        assert set(validation_report["classification_report"]) >= {
            "Incident",
            "Request",
            "Problem",
            "Change",
        }
        raw_markers = (
            "synthpiiuser",
            "synthetichost",
            "privatepath",
            "192.0.2.10",
        )
        assert not any(marker in json.dumps(validation_report) for marker in raw_markers)

        if estimator == result["selected_estimator"]:
            for name, value in result["test_metrics"].items():
                assert run.data.metrics[f"test_{name}"] == value
            test_report_path = client.download_artifacts(
                run_id, "evaluation/test_report.json"
            )
            test_report = json.loads(
                Path(test_report_path).read_text(encoding="utf-8")
            )
            assert test_report["split"] == "test"
            assert not any(marker in json.dumps(test_report) for marker in raw_markers)
        else:
            assert all(not name.startswith("test_") for name in run.data.metrics)
            logged_models = client.search_logged_models(
                experiment_ids=[run.info.experiment_id],
                filter_string=f"source_run_id = '{run_id}'",
                max_results=100,
            )
            assert not logged_models


def test_unified_workflow_registers_selected_run_without_retraining(
    monkeypatch, tmp_path
):
    database = tmp_path / "unified-mlflow.db"
    tracking_uri = f"sqlite:///{database.as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("ACSS_MLFLOW_LOCAL_STORE", str(tmp_path))
    monkeypatch.setenv("MLFLOW_EXPERIMENT_AUTO_TRIAGE", "test-unified-classification")
    original_train_service = tracking_workflow.run_classification_service
    training_calls = []
    trained_models = {}

    def count_training_calls(*args, **kwargs):
        estimator = kwargs["config"].estimator
        training_calls.append(estimator)
        result = original_train_service(*args, **kwargs)
        trained_models[estimator] = result.model
        return result

    monkeypatch.setattr(
        tracking_workflow, "run_classification_service", count_training_calls
    )
    result = track_synthetic_comparison(register_candidate=True)

    assert training_calls == ["LinearSVC", "LogisticRegression"]
    assert result["registry_used"] is True
    assert result["registry"]["source_run_id"] == result["selected_run_id"]
    assert result["registry"]["alias_assigned"] == "false"
    client = MlflowClient(tracking_uri=tracking_uri)
    registered = client.get_model_version(
        SYNTHETIC_MODEL_NAME, result["registry"]["version"]
    )
    assert registered.run_id == result["selected_run_id"]
    assert "candidate" not in registered.aliases
    assert "champion" not in registered.aliases
    restored = mlflow.sklearn.load_model(
        f"models:/{SYNTHETIC_MODEL_NAME}/{result['registry']['version']}"
    )
    assert restored.named_steps["pii"].version == result["anonymizer_version"]
    test_texts = create_synthetic_splits()["test"].texts[:3]
    assert restored.predict(test_texts).tolist() == trained_models[
        result["selected_estimator"]
    ].predict(test_texts).tolist()
    retry = register_selected_synthetic_run(result["selected_run_id"])
    assert retry["version"] == result["registry"]["version"]
    assert training_calls == ["LinearSVC", "LogisticRegression"]


def test_training_failure_reports_stage_without_underlying_error_details(monkeypatch):
    def fail_training(_splits):
        raise RuntimeError("private underlying detail")

    monkeypatch.setattr(tracking_workflow, "_fit_candidates", fail_training)
    with pytest.raises(ClassificationWorkflowError) as captured:
        track_synthetic_comparison()
    assert captured.value.stage == "training"
    assert captured.value.failure_type == "RuntimeError"
    assert captured.value.partial_result["workflow_status"] == "incomplete"
    assert "private underlying detail" not in str(captured.value)
    assert captured.value.partial_result["dataset_fingerprint"].startswith("sha256:")


def _patch_fast_workflow(monkeypatch):
    metric_template = {
        "accuracy": 0.5,
        "precision_macro": 0.5,
        "recall_macro": 0.5,
        "f1_macro": 0.5,
        "f1_weighted": 0.5,
    }
    model = SimpleNamespace(
        named_steps={"pii": SimpleNamespace(version="1.0.0")}
    )
    results = {
        name: SimpleNamespace(
            validation_metrics={**metric_template, "f1_macro": 0.8 if name == "LinearSVC" else 0.7},
            model=model,
            code_version="git:test+dirty",
            code_state="working-tree-modified",
            working_tree_fingerprint="sha256:" + "a" * 64,
            code_fingerprint_complete=True,
            code_fingerprint_scope="test-scope",
            code_fingerprint_status="complete",
        )
        for name in ESTIMATORS
    }
    monkeypatch.setattr(tracking_workflow, "_fit_candidates", lambda _splits: results)
    monkeypatch.setattr(
        tracking_workflow,
        "evaluate_classifier",
        lambda *_args: dict(metric_template),
    )
    monkeypatch.setattr(tracking_workflow, "_verify_logged_runs", lambda *args: None)

    class TagClient:
        def __init__(self, **_kwargs):
            pass

        def set_tag(self, *_args):
            return None

    monkeypatch.setattr(tracking_workflow, "MlflowClient", TagClient)


def test_tracking_failure_reports_partial_run_state(monkeypatch):
    _patch_fast_workflow(monkeypatch)
    calls = []

    def log_then_fail(*_args, **_kwargs):
        calls.append(True)
        if len(calls) == 1:
            return "winner-run-id"
        raise RuntimeError("private tracking detail")

    monkeypatch.setattr(tracking_workflow, "log_classification_result", log_then_fail)

    with pytest.raises(ClassificationWorkflowError) as captured:
        track_synthetic_comparison()

    assert captured.value.stage == "tracking"
    assert captured.value.failure_type == "RuntimeError"
    assert captured.value.partial_result["workflow_status"] == "incomplete"
    assert "private tracking detail" not in str(captured.value)
    assert captured.value.partial_result["selected_run_id"] == "winner-run-id"
    assert captured.value.partial_result["run_ids"] == {"LinearSVC": "winner-run-id"}


@pytest.mark.parametrize(
    ("failure_stage", "expected_partial_key"),
    [
        ("registration", None),
        ("registry_verification", "registered_version"),
    ],
)
def test_registry_stage_failures_are_explicit_and_preserve_partial_state(
    monkeypatch, failure_stage, expected_partial_key
):
    _patch_fast_workflow(monkeypatch)
    run_counter = count()
    monkeypatch.setattr(
        tracking_workflow,
        "log_classification_result",
        lambda _result, **_kwargs: f"run-{next(run_counter)}",
    )
    monkeypatch.setattr(
        tracking_workflow,
        "register_run_model",
        lambda *_args, **_kwargs: (
            (_ for _ in ()).throw(RuntimeError("simulated registry registration failure"))
            if failure_stage == "registration"
            else 7
        ),
    )
    monkeypatch.setattr(
        tracking_workflow,
        "_verify_registered_version",
        lambda **_kwargs: (_ for _ in ()).throw(
            RuntimeError("simulated verification failure")
        ),
    )

    with pytest.raises(ClassificationWorkflowError) as captured:
        track_synthetic_comparison(register_candidate=True)

    assert captured.value.stage == failure_stage
    assert captured.value.failure_type == "RuntimeError"
    assert captured.value.partial_result["workflow_status"] == "incomplete"
    if expected_partial_key:
        assert captured.value.partial_result[expected_partial_key] == "7"
    assert captured.value.partial_result["selected_run_id"]
