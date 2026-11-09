import json

import pytest
pytest.importorskip("mlflow")
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

from mlops.mlflow.config import MlflowConfig
from mlops.mlflow.registry import promote_model, register_run_model, rollback_champion
from mlops.mlflow.tracking import (
    configure_tracking,
    log_json_artifact,
    log_metrics,
    log_parameters,
    log_sklearn_model,
    start_experiment_run,
)


def _configure_tmp_tracking(monkeypatch, tmp_path):
    monkeypatch.setenv("ACSS_MLFLOW_LOCAL_STORE", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_AUTO_TRIAGE", "test-auto-triage")
    configure_tracking()


def test_mlflow_configuration_has_component_experiments_and_sqlite_default(monkeypatch, tmp_path):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.setenv("ACSS_MLFLOW_LOCAL_STORE", str(tmp_path))
    config = MlflowConfig.from_env()
    assert config.tracking_uri.startswith("sqlite:///")
    assert config.local_artifact_path == tmp_path / "artifacts"
    assert config.experiment_name("auto_triage") == "acss-auto-triage"
    assert config.experiment_name("rag") == "acss-rag-drafting"
    assert config.experiment_name("anomaly") == "acss-anomaly-detection"


def test_tracking_logs_parameters_metrics_artifacts_and_loadable_model(monkeypatch, tmp_path):
    _configure_tmp_tracking(monkeypatch, tmp_path)
    dataset = load_iris(as_frame=True)
    model = LogisticRegression(max_iter=200).fit(dataset.data, dataset.target)

    with start_experiment_run(
        "auto_triage",
        run_name="tracking-integration",
        parameters={"model_name": "LogisticRegression", "configuration": {"max_iter": 200}},
    ) as run:
        log_metrics({"f1_macro": 0.9})
        log_json_artifact({"result": "test"}, "reports/evaluation.json")
        model_info = log_sklearn_model(model, input_example=dataset.data.head(2))
        run_id = run.info.run_id

    stored_run = MlflowClient().get_run(run_id)
    experiment = MlflowClient().get_experiment(stored_run.info.experiment_id)
    assert experiment.artifact_location.startswith((tmp_path / "artifacts").as_uri())
    assert stored_run.data.params["model_name"] == "LogisticRegression"
    assert json.loads(stored_run.data.params["configuration"]) == {"max_iter": 200}
    assert stored_run.data.metrics["f1_macro"] == 0.9
    client = MlflowClient()
    assert any(item.path == "reports/evaluation.json" for item in client.list_artifacts(run_id, "reports"))
    loaded_model = mlflow.sklearn.load_model(model_info.model_uri)
    assert loaded_model.predict(dataset.data.head(1)).shape == (1,)


def test_registry_registration_alias_validation_and_rollback(monkeypatch, tmp_path):
    _configure_tmp_tracking(monkeypatch, tmp_path)
    dataset = load_iris(as_frame=True)
    model = LogisticRegression(max_iter=200).fit(dataset.data, dataset.target)

    with start_experiment_run("auto_triage", run_name="registry-integration") as run:
        log_metrics({"f1_macro": 0.9})
        log_sklearn_model(model)
        run_id = run.info.run_id

    client = MlflowClient()
    model_name = "test-acss-classifier"
    version_one = register_run_model(
        run_id, model_name, minimums={"f1_macro": 0.8}
    )
    promote_model(
        model_name,
        version_one,
        minimums={"f1_macro": 0.8},
        alias="champion",
    )
    assert str(client.get_model_version_by_alias(model_name, "champion").version) == str(version_one)

    with start_experiment_run("auto_triage", run_name="registry-next-version") as run:
        log_metrics({"f1_macro": 0.92})
        log_sklearn_model(model)
        run_id_two = run.info.run_id
    version_two = register_run_model(
        run_id_two, model_name, minimums={"f1_macro": 0.8}
    )
    with pytest.raises(ValueError, match="below required minimum"):
        promote_model(
            model_name,
            version_two,
            minimums={"f1_macro": 0.95},
            alias="champion",
        )
    assert str(client.get_model_version_by_alias(model_name, "champion").version) == str(version_one)

    promote_model(
        model_name,
        version_two,
        minimums={"f1_macro": 0.8},
        alias="champion",
    )
    assert str(client.get_model_version_by_alias(model_name, "champion").version) == str(version_two)
    assert client.get_model_version(model_name, str(version_one)).tags["acss.lifecycle_state"] == "Archived"

    with pytest.raises(MlflowException):
        rollback_champion(model_name, 999, reason="unknown version")
    assert str(client.get_model_version_by_alias(model_name, "champion").version) == str(version_two)

    rollback_champion(model_name, version_one, reason="integration test rollback")
    assert str(client.get_model_version_by_alias(model_name, "champion").version) == str(version_one)
    assert client.get_model_version(model_name, str(version_one)).tags["acss.rollback_reason"] == "integration test rollback"


def test_registry_rejects_run_below_registration_threshold(monkeypatch, tmp_path):
    _configure_tmp_tracking(monkeypatch, tmp_path)
    with start_experiment_run("auto_triage", run_name="registry-below-threshold") as run:
        log_metrics({"f1_macro": 0.7})
        run_id = run.info.run_id

    with pytest.raises(ValueError, match="below required minimum"):
        register_run_model(
            run_id, "test-acss-rejected-model", minimums={"f1_macro": 0.8}
        )


def test_tracking_rejects_non_finite_metrics():
    with pytest.raises(ValueError, match="finite"):
        log_metrics({"invalid": float("nan")})


def test_tracking_rejects_sensitive_metadata_keys():
    from mlops.mlflow.tracking import log_parameters

    with pytest.raises(ValueError, match="sensitive metadata"):
        log_parameters({"ticket_text": "private support ticket"})


def test_tracking_rejects_sensitive_values_inside_nested_lists():
    from mlops.mlflow.tracking import log_parameters

    with pytest.raises(ValueError, match="email address"):
        log_parameters({"training_configuration": {"labels": [[{"contact": "person@example.com"}]]}})


def test_json_artifact_path_must_be_relative():
    with pytest.raises(ValueError, match="relative path"):
        log_json_artifact({}, "../outside.json")
    with pytest.raises(ValueError, match="relative path"):
        log_json_artifact({}, r"..\outside.json")
