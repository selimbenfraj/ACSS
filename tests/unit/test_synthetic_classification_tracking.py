import json
from pathlib import Path
from types import SimpleNamespace

from mlflow import MlflowClient

from mlops.mlflow.config import get_config
from scripts.track_synthetic_classification import (
    ESTIMATORS,
    _select_estimator,
    track_synthetic_comparison,
)


def test_model_selection_uses_validation_only_with_deterministic_tiebreak():
    metrics = {
        name: SimpleNamespace(
            validation_metrics={
                "f1_macro": 0.9,
                "accuracy": 0.9,
            }
        )
        for name in ESTIMATORS
    }

    assert _select_estimator(metrics) == "LinearSVC"


def test_synthetic_tracking_logs_safe_runs_and_aggregate_artifacts(
    monkeypatch, tmp_path
):
    database = tmp_path / "mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{database.as_posix()}")
    monkeypatch.setenv("ACSS_MLFLOW_LOCAL_STORE", str(tmp_path))
    monkeypatch.setenv("MLFLOW_EXPERIMENT_AUTO_TRIAGE", "test-synthetic-auto-triage")

    result = track_synthetic_comparison()

    assert result["experiment"] == "test-synthetic-auto-triage"
    assert set(result["run_ids"]) == set(ESTIMATORS)
    assert result["registry_used"] is False
    assert result["model_artifact_logged"] is False
    client = MlflowClient(tracking_uri=get_config().tracking_uri)
    experiment = client.get_experiment_by_name(result["experiment"])
    assert experiment is not None

    for estimator, run_id in result["run_ids"].items():
        run = client.get_run(run_id)
        assert run.info.experiment_id == experiment.experiment_id
        assert run.data.params["estimator"] == estimator
        assert run.data.params["dataset_size"] == "48"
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
