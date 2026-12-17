import json
from pathlib import Path

import pytest
from mlflow import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

import ai_engine.classification.service as classification_service
from ai_engine.classification.data import TextClassificationSplit
from ai_engine.classification.provenance import (
    CODE_FINGERPRINT_SCOPE,
    CodeProvenance,
)
from ai_engine.classification.predict import load_classifier, predict_text, save_classifier
from ai_engine.classification.preprocessing import ClassificationEstimatorConfig
from ai_engine.classification.preprocessing import TfidfSvmConfig
from ai_engine.classification.service import run_classification_service
from scripts.synthetic_classification_baseline import (
    MODEL_CONFIG,
    create_synthetic_splits,
)


def _service_splits():
    splits = create_synthetic_splits()
    return (
        TextClassificationSplit(splits["train"].texts, splits["train"].labels),
        TextClassificationSplit(
            splits["validation"].texts,
            splits["validation"].labels,
        ),
    )


@pytest.mark.parametrize("estimator", ["LinearSVC", "LogisticRegression"])
def test_service_trains_evaluates_predicts_and_serializes_synthetic_data(
    estimator, tmp_path
):
    train, validation = _service_splits()
    result = run_classification_service(
        train,
        validation,
        config=ClassificationEstimatorConfig(estimator, MODEL_CONFIG),
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        test_size=12,
        tracking=False,
    )

    assert result.run_id is None
    assert result.config.estimator == estimator
    assert result.dataset_fingerprint.startswith("sha256:")
    assert result.code_state in {"clean", "working-tree-modified"}
    if result.code_state == "clean":
        assert "+dirty" not in result.code_version
    else:
        assert result.code_version.endswith("+dirty")
    assert all(result.validation_metrics[name] == 1.0 for name in (
        "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"
    ))
    expected_model_type = LinearSVC if estimator == "LinearSVC" else LogisticRegression
    assert isinstance(result.model.named_steps["classifier"], expected_model_type)
    assert result.model.named_steps["pii"].version == "1.0.0"
    assert predict_text(result.model, validation.texts[0]) in {
        "Incident", "Request", "Problem", "Change"
    }

    artifact = save_classifier(result.model, tmp_path / f"{estimator}.joblib")
    restored = load_classifier(artifact)
    assert restored.named_steps["pii"].version == "1.0.0"
    assert (
        restored.predict(validation.texts).tolist()
        == result.model.predict(validation.texts).tolist()
    )


def test_tracking_disabled_does_not_call_mlflow_adapter(monkeypatch):
    from ai_engine.classification import tracking

    def fail_if_called(*args, **kwargs):
        raise AssertionError("tracking adapter must not run when tracking is disabled")

    monkeypatch.setattr(tracking, "log_classification_result", fail_if_called)
    train, validation = _service_splits()
    result = run_classification_service(
        train,
        validation,
        config=ClassificationEstimatorConfig("LinearSVC", MODEL_CONFIG),
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        tracking=False,
    )

    assert result.run_id is None


def test_tracking_enabled_records_reproducibility_and_safe_aggregates(
    monkeypatch, tmp_path
):
    database = tmp_path / "tracking.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{database.as_posix()}")
    monkeypatch.setenv("ACSS_MLFLOW_LOCAL_STORE", str(tmp_path))
    monkeypatch.setenv("MLFLOW_EXPERIMENT_AUTO_TRIAGE", "test-classification-service")
    train, validation = _service_splits()

    result = run_classification_service(
        train,
        validation,
        config=ClassificationEstimatorConfig("LogisticRegression", MODEL_CONFIG),
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        test_size=12,
        tracking=True,
    )

    assert result.run_id
    client = MlflowClient(tracking_uri=f"sqlite:///{database.as_posix()}")
    run = client.get_run(result.run_id)
    assert run.data.params["estimator"] == "LogisticRegression"
    assert run.data.params["dataset_provenance"] == "synthetic"
    assert run.data.params["dataset_version"] == "synthetic-v1"
    assert run.data.params["test_size"] == "12"
    assert run.data.params["random_seed"] == "42"
    assert run.data.params["estimator_random_state"] == "42"
    assert run.data.params["dataset_fingerprint"] == result.dataset_fingerprint
    assert run.data.tags["acss.run.kind"] == "training"
    assert run.data.tags["acss.dataset.provenance"] == "synthetic"
    assert run.data.tags["acss.code.state"] == result.code_state
    assert run.data.tags["acss.dataset.fingerprint"] == result.dataset_fingerprint
    assert run.data.tags["acss.code.fingerprint"] == (
        result.working_tree_fingerprint or "unavailable"
    )
    assert run.data.tags["acss.code.fingerprint.complete"] == str(
        result.code_fingerprint_complete
    ).lower()
    for metric in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"):
        assert run.data.metrics[metric] == result.validation_metrics[metric]
    root_entries = {item.path for item in client.list_artifacts(result.run_id)}
    assert root_entries == {"configuration", "evaluation"}
    protocol_path = client.download_artifacts(
        result.run_id, "configuration/classification_protocol.json"
    )
    protocol = json.loads(Path(protocol_path).read_text(encoding="utf-8"))
    assert protocol["reproducibility"]["fingerprint_scope"] == [
        "train",
        "validation",
    ]
    assert {item.path for item in client.list_artifacts(result.run_id, "evaluation")} == {
        "evaluation/validation_report.json"
    }
    assert not any("model" in item.path.casefold() for item in client.list_artifacts(result.run_id))


def test_tracking_continues_when_git_provenance_is_unavailable(monkeypatch, tmp_path):
    database = tmp_path / "git-unavailable.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{database.as_posix()}")
    monkeypatch.setenv("ACSS_MLFLOW_LOCAL_STORE", str(tmp_path))
    monkeypatch.setenv("MLFLOW_EXPERIMENT_AUTO_TRIAGE", "test-missing-git-provenance")
    unavailable = CodeProvenance(
        code_version="unavailable",
        code_state="working-tree-state-unavailable",
        working_tree_fingerprint=None,
        fingerprint_complete=False,
        fingerprint_scope=CODE_FINGERPRINT_SCOPE,
        untracked_source_files_included=None,
        fingerprint_status="git_unavailable",
    )
    monkeypatch.setattr(
        classification_service,
        "collect_code_provenance",
        lambda _repository_root: unavailable,
    )
    train, validation = _service_splits()

    result = run_classification_service(
        train,
        validation,
        config=ClassificationEstimatorConfig("LinearSVC", MODEL_CONFIG),
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        tracking=True,
    )

    client = MlflowClient(tracking_uri=f"sqlite:///{database.as_posix()}")
    run = client.get_run(result.run_id)
    assert run.data.tags["acss.code.version"] == "unavailable"
    assert run.data.tags["acss.code.state"] == "working-tree-state-unavailable"
    assert run.data.tags["acss.code.fingerprint"] == "unavailable"
    assert run.data.tags["acss.code.fingerprint.complete"] == "false"
    assert run.data.tags["acss.code.fingerprint.status"] == "git_unavailable"
    assert run.data.tags["acss.code.fingerprint.scope"] == CODE_FINGERPRINT_SCOPE
    artifact_path = client.download_artifacts(
        result.run_id, "configuration/classification_protocol.json"
    )
    protocol = json.loads(Path(artifact_path).read_text(encoding="utf-8"))
    assert protocol["working_tree_fingerprint"] is None
    assert protocol["code_fingerprint_complete"] is False
    assert protocol["code_fingerprint_status"] == "git_unavailable"


def test_service_rejects_invalid_provenance_and_training_data():
    train, validation = _service_splits()
    with pytest.raises(ValueError, match="dataset_provenance"):
        run_classification_service(
            train,
            validation,
            dataset_provenance="",
            dataset_version="synthetic-v1",
        )
    with pytest.raises(TypeError, match="TextClassificationSplit"):
        run_classification_service(
            ("not", "a", "split"),
            validation,
            dataset_provenance="synthetic",
            dataset_version="synthetic-v1",
        )
    incomplete = TextClassificationSplit(train.texts[:1], train.labels[:1])
    with pytest.raises(ValueError, match="must not be empty|missing labels"):
        run_classification_service(
            incomplete,
            validation,
            dataset_provenance="synthetic",
            dataset_version="synthetic-v1",
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"estimator": "RandomForest"},
        {"estimator": []},
        {"logistic_max_iter": 0},
        {"tfidf": object()},
    ],
)
def test_estimator_configuration_rejects_invalid_values(kwargs):
    with pytest.raises((TypeError, ValueError)):
        ClassificationEstimatorConfig(**kwargs)


def test_existing_linear_svc_configuration_remains_compatible():
    config = TfidfSvmConfig(min_df=1, c=0.5, random_state=17)
    result = ClassificationEstimatorConfig("LinearSVC", config)

    assert result.to_dict()["estimator"] == "LinearSVC"
    assert result.to_dict()["tfidf"]["c"] == 0.5
