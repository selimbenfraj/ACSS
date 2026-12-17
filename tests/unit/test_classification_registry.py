import json
import mlflow
from mlflow import MlflowClient
import pytest
from pathlib import Path
import yaml

from ai_engine.classification.data import TextClassificationSplit
from ai_engine.classification.service import run_classification_service
from ai_engine.classification.tracking import log_classification_result
from ai_engine.classification.inference import ModelResolutionError
from ai_engine.classification.preprocessing import ClassificationEstimatorConfig
from mlops.mlflow.registry import promote_model, register_run_model
from mlops.mlflow.serving import (
    resolve_classification_model,
)
from scripts.synthetic_classification_baseline import (
    MODEL_CONFIG,
    SPLIT_CONFIGURATION,
    create_synthetic_splits,
)


def _configure_isolated_registry(monkeypatch, tmp_path):
    database = tmp_path / "registry.db"
    tracking_uri = f"sqlite:///{database.as_posix()}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("ACSS_MLFLOW_LOCAL_STORE", str(tmp_path))
    monkeypatch.setenv("MLFLOW_EXPERIMENT_AUTO_TRIAGE", "test-classification-registry")
    return tracking_uri


def test_register_synthetic_candidate_preserves_pipeline_and_metadata(
    monkeypatch, tmp_path
):
    tracking_uri = _configure_isolated_registry(monkeypatch, tmp_path)
    splits = create_synthetic_splits()
    training = TextClassificationSplit(
        splits["train"].texts,
        splits["train"].labels,
    )
    validation = TextClassificationSplit(
        splits["validation"].texts,
        splits["validation"].labels,
    )
    result = run_classification_service(
        training,
        validation,
        config=ClassificationEstimatorConfig("LinearSVC", MODEL_CONFIG),
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        split_seed=2030,
        test_size=len(splits["test"].examples),
        tracking=False,
    )
    predictions_before = result.model.predict(validation.texts).tolist()
    dataset_fingerprint = result.dataset_fingerprint
    run_id = log_classification_result(
        result,
        log_model=True,
        protocol_metadata={
            "dataset_fingerprint": dataset_fingerprint,
            "fingerprint_algorithm": "sha256",
            "fingerprint_scope": ["train", "validation"],
            "split_configuration": SPLIT_CONFIGURATION,
            "candidate_model_families": ["LinearSVC"],
            "training_protocol": "single configured estimator; no model selection",
        },
    )
    logged_protocol_path = MlflowClient(tracking_uri=tracking_uri).download_artifacts(
        run_id, "configuration/classification_protocol.json"
    )
    logged_protocol = json.loads(
        Path(logged_protocol_path).read_text(encoding="utf-8")
    )
    assert logged_protocol["reproducibility"]["fingerprint_scope"] == [
        "train",
        "validation",
    ]

    model_name = "test-acss-synthetic-classification"
    # A zero floor satisfies the Registry API in this synthetic-only exercise;
    # it is not an ACSS business quality threshold.
    import mlops.mlflow.registry as registry

    original_client = registry.MlflowClient
    fail_once = {"enabled": True}

    class FailLifecycleTagClient(original_client):
        def set_model_version_tag(self, name, model_version, key, value):
            if key == registry.LIFECYCLE_TAG and fail_once["enabled"]:
                fail_once["enabled"] = False
                raise RuntimeError("simulated lifecycle tag failure")
            return super().set_model_version_tag(name, model_version, key, value)

    monkeypatch.setattr(registry, "MlflowClient", FailLifecycleTagClient)
    with pytest.raises(RuntimeError, match="simulated lifecycle tag failure"):
        register_run_model(run_id, model_name, minimums={"f1_macro": 0.0})
    monkeypatch.setattr(registry, "MlflowClient", original_client)
    version = register_run_model(run_id, model_name, minimums={"f1_macro": 0.0})
    assert register_run_model(
        run_id, model_name, minimums={"f1_macro": 0.0}
    ) == version
    with pytest.raises(RuntimeError, match="controlled promotion API"):
        promote_model(model_name, version, minimums={"f1_macro": 0.0})

    client = MlflowClient(tracking_uri=tracking_uri)
    registered = client.get_model_version(model_name, str(version))
    assert registered.tags["acss.component"] == "classification"
    assert registered.tags["acss.task"] == "multilingual_type"
    assert registered.tags["acss.dataset.provenance"] == "synthetic"
    assert registered.tags["acss.dataset.version"] == "synthetic-v1"
    assert registered.tags["acss.dataset.fingerprint"] == dataset_fingerprint
    assert registered.tags["acss.model.family"] == "LinearSVC"
    assert registered.tags["acss.anonymizer.version"] == "1.0.0"
    assert registered.tags["acss.source_run_id"] == run_id
    assert registered.tags["acss.code.version"] == result.code_version
    assert registered.tags["acss.code.state"] == result.code_state
    assert registered.tags["acss.code.fingerprint"] == (
        result.working_tree_fingerprint or "unavailable"
    )
    assert registered.tags["acss.code.fingerprint.complete"] == str(
        result.code_fingerprint_complete
    ).lower()
    assert registered.tags["acss.lifecycle_state"] == "Staging"
    assert "candidate" not in registered.aliases
    assert "champion" not in registered.aliases

    loaded = mlflow.sklearn.load_model(f"models:/{model_name}/{version}")
    assert loaded.named_steps["pii"].version == "1.0.0"
    assert loaded.predict(validation.texts).tolist() == predictions_before
    with pytest.raises(ModelResolutionError, match="explicit test-only opt-in"):
        resolve_classification_model(model_name, version=version)
    with pytest.raises(ModelResolutionError, match="confidence semantics"):
        resolve_classification_model(model_name, version=version, allow_synthetic=True)

    unsafe_artifact = tmp_path / "unsafe-model"
    unsafe_artifact.mkdir()
    (unsafe_artifact / "MLmodel").write_text(
        yaml.safe_dump(
            {
                "flavors": {
                    "sklearn": {
                        "serialization_format": "skops",
                        "skops_trusted_types": [
                            "ai_engine.classification.pii.anonymizer.PIIAnonymizer",
                            "custom.unreviewed.Transformer",
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    with monkeypatch.context() as unsafe_patch:
        unsafe_patch.setattr(
            mlflow.artifacts,
            "download_artifacts",
            lambda **_kwargs: str(unsafe_artifact),
        )
        unsafe_patch.setattr(
            mlflow.sklearn,
            "load_model",
            lambda *_args, **_kwargs: pytest.fail("unsafe artifact must not be loaded"),
        )
        with pytest.raises(ModelResolutionError, match="confidence semantics"):
            resolve_classification_model(
                model_name, version=version, allow_synthetic=True
            )
    vocabulary = set(loaded.named_steps["tfidf"].vocabulary_)
    assert not any(
        token.startswith(("synthpiiuser", "synthetichost", "privatepath"))
        for token in vocabulary
    )

    run = client.get_run(run_id)
    logged_models = client.search_logged_models(
        experiment_ids=[run.info.experiment_id],
        filter_string=f"source_run_id = '{run_id}'",
        max_results=100,
    )
    assert len(logged_models) == 1
    assert logged_models[0].name == "model"
    model_directory = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{logged_models[0].model_id}"
    )
    model_metadata = mlflow.models.Model.load(
        str(Path(model_directory) / "MLmodel")
    )
    assert model_metadata.signature is None
    assert model_metadata.saved_input_example_info is None
    sklearn_flavor = model_metadata.flavors["sklearn"]
    assert sklearn_flavor["serialization_format"] == "skops"
    assert sklearn_flavor["skops_trusted_types"] == [
        "ai_engine.classification.pii.anonymizer.PIIAnonymizer"
    ]
    client.set_model_version_tag(
        model_name, version, "acss.dataset.version", "conflicting-version"
    )
    with pytest.raises(ValueError, match="metadata conflicts"):
        register_run_model(run_id, model_name, minimums={"f1_macro": 0.0})


def test_registration_failure_when_run_has_no_logged_model(monkeypatch, tmp_path):
    tracking_uri = _configure_isolated_registry(monkeypatch, tmp_path)
    from mlops.mlflow.tracking import log_metrics, start_experiment_run

    with start_experiment_run("auto_triage", run_name="synthetic-no-model") as run:
        log_metrics({"f1_macro": 1.0})
        run_id = run.info.run_id

    try:
        register_run_model(
            run_id,
            "test-acss-missing-logged-model",
            minimums={"f1_macro": 0.0},
        )
    except ValueError as error:
        assert "Expected exactly one logged model" in str(error)
    else:
        raise AssertionError("Registration without a logged model must fail")
    assert MlflowClient(tracking_uri=tracking_uri).get_run(run_id).data.metrics["f1_macro"] == 1.0


def test_registration_copies_source_metadata_and_rejects_conflicting_override(
    monkeypatch, tmp_path
):
    tracking_uri = _configure_isolated_registry(monkeypatch, tmp_path)
    from mlops.mlflow.tracking import log_metrics, start_experiment_run

    tags = {
        "acss.component": "classification",
        "acss.dataset.provenance": "synthetic",
        "acss.dataset.version": "synthetic-v1",
    }
    with start_experiment_run(
        "auto_triage",
        run_name="synthetic-tag-conflict",
        tags=tags,
    ) as run:
        log_metrics({"f1_macro": 1.0})
        run_id = run.info.run_id
    # No model means a conflict is rejected before registration is attempted.
    try:
        register_run_model(
            run_id,
            "test-acss-tag-conflict",
            minimums={"f1_macro": 0.0},
            tags={"acss.dataset.provenance": "real"},
        )
    except ValueError as error:
        assert "conflicts with source-run metadata" in str(error)
    else:
        raise AssertionError("Conflicting provenance must be rejected")
    assert MlflowClient(tracking_uri=tracking_uri).get_run(run_id).data.tags[
        "acss.dataset.provenance"
    ] == "synthetic"


def test_champion_requires_non_synthetic_source_and_human_approval_record(
    monkeypatch,
):
    import mlops.mlflow.registry as registry

    version = type(
        "Version",
        (),
        {
            "name": "test-classifier",
            "version": "1",
            "tags": {"acss.source_run_id": "source-1", "acss.dataset.provenance": "synthetic"},
        },
    )()

    class Client:
        def get_run(self, run_id):
            return type(
                "Run",
                (),
                {
                    "data": type(
                        "Data",
                        (),
                        {
                            "tags": {
                                "acss.dataset.provenance": version.tags[
                                    "acss.dataset.provenance"
                                ]
                            }
                        },
                    )()
                },
            )()

        def set_model_version_tag(self, model_name, version_number, key, value):
            version.tags[key] = value

        def set_registered_model_alias(self, model_name, alias, version_number):
            version.aliases = {alias: version_number}

    monkeypatch.setattr(registry, "configure_tracking", lambda: None)
    monkeypatch.setattr(registry, "MlflowClient", Client)
    monkeypatch.setattr(registry, "_require_ready_version", lambda *_args: version)
    monkeypatch.setattr(registry, "_load_validation_metrics", lambda _version: {"f1_macro": 1.0})
    monkeypatch.setattr(registry, "_get_alias_version", lambda *_args: None)
    monkeypatch.setattr(registry, "_sync_lifecycle_tags", lambda *_args: None)

    with pytest.raises(RuntimeError, match="controlled promotion API"):
        promote_model("test-classifier", 1, minimums={"f1_macro": 0.0}, alias="champion")

    version.tags["acss.dataset.provenance"] = "controlled-test"
    with pytest.raises(RuntimeError, match="controlled promotion API"):
        promote_model(
            "test-classifier", 1, minimums={"f1_macro": 0.0},
            alias="champion", approval_record="test-only-not-a-real-approval",
        )
    assert not getattr(version, "aliases", {})


def test_rollback_records_reason_without_overwriting_model_history(monkeypatch):
    import mlops.mlflow.registry as registry

    version = type("Version", (), {"name": "test-classifier", "version": "1", "tags": {}})()
    version.tags["acss.promotion.history.prior.completed"] = json.dumps(
        {"action": "promotion", "alias": "champion", "status": "COMPLETED"}
    )
    calls = []

    class Client:
        def get_model_version(self, model_name, version_number):
            return version

        def set_registered_model_alias(self, model_name, alias, version):
            calls.append(("alias", model_name, alias, version))

        def set_model_version_tag(self, model_name, version_number, key, value):
            calls.append(("tag", model_name, str(version_number), key, value))
            if key == registry.ROLLBACK_INTENT_TAG:
                version.tags[key] = value

        def delete_model_version_tag(self, model_name, version_number, key):
            calls.append(("delete-tag", model_name, str(version_number), key))
            version.tags.pop(key, None)

    monkeypatch.setattr(registry, "configure_tracking", lambda: None)
    monkeypatch.setattr(registry, "MlflowClient", Client)
    monkeypatch.setattr(registry, "_require_ready_version", lambda *_args: version)
    monkeypatch.setattr(registry, "_get_alias_version", lambda *_args: "2")
    monkeypatch.setattr(registry, "_sync_lifecycle_tags", lambda *_args: None)

    registry.rollback_champion("test-classifier", 1, reason="unit-test rollback reason")

    assert ("alias", "test-classifier", "champion", "1") in calls
    assert (
        "tag",
        "test-classifier",
        "1",
        "acss.rollback_reason",
        "unit-test rollback reason",
    ) in calls


def test_rollback_retries_after_partial_alias_update_without_losing_history(monkeypatch):
    import mlops.mlflow.registry as registry

    target = type("Version", (), {"name": "test-classifier", "version": "1", "tags": {}})()
    target.tags["acss.promotion.history.prior.completed"] = json.dumps(
        {"action": "promotion", "alias": "champion", "status": "COMPLETED"}
    )
    aliases = {"champion": "2", "candidate": "3"}
    history = ["1", "2", "3"]
    sync_attempts = 0

    class Client:
        def get_model_version(self, model_name, version_number):
            return target

        def set_registered_model_alias(self, model_name, alias, version_number):
            aliases[alias] = str(version_number)

        def set_model_version_tag(self, model_name, version_number, key, value):
            target.tags[key] = value

        def delete_model_version_tag(self, model_name, version_number, key):
            target.tags.pop(key, None)

    def get_alias(_client, _model_name, alias):
        return aliases.get(alias)

    def sync(_client, _model_name):
        nonlocal sync_attempts
        sync_attempts += 1
        if sync_attempts == 1:
            raise RuntimeError("simulated lifecycle tag failure")

    monkeypatch.setattr(registry, "configure_tracking", lambda: None)
    monkeypatch.setattr(registry, "MlflowClient", Client)
    monkeypatch.setattr(registry, "_require_ready_version", lambda *_args: target)
    monkeypatch.setattr(registry, "_get_alias_version", get_alias)
    monkeypatch.setattr(registry, "_sync_lifecycle_tags", sync)

    with pytest.raises(RuntimeError, match="simulated lifecycle tag failure"):
        registry.rollback_champion("test-classifier", 1, reason="test recovery")
    assert aliases == {"champion": "1", "candidate": "3"}
    assert history == ["1", "2", "3"]
    assert registry.ROLLBACK_INTENT_TAG in target.tags

    registry.rollback_champion("test-classifier", 1, reason="test recovery")
    assert aliases == {"champion": "1", "candidate": "3"}
    assert history == ["1", "2", "3"]
    assert target.tags["acss.rollback_reason"] == "test recovery"
    assert registry.ROLLBACK_INTENT_TAG not in target.tags
