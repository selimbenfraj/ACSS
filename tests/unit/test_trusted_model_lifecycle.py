from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from ai_engine.classification.inference import ModelLoadingError, ModelResolutionError
from ai_engine.classification.pii.anonymizer import PIIAnonymizer
from backend.app.main import app
from backend.app.services import model_lifecycle
from mlops.mlflow import serving
from mlops.mlflow.registry import LOGGED_MODEL_ID_TAG


TRUST_TAGS = {
    "acss.component": "classification",
    "acss.task": "multilingual_type",
    "acss.dataset.provenance": "approved-internal",
    "acss.dataset.version": "dataset-v1",
    "acss.model.family": "ProbabilityTestClassifier",
    "acss.anonymizer.version": "1.0.0",
    "acss.preprocessing.contract": "pii>tfidf>classifier:v1",
    "acss.label.contract": '["Change","Incident","Problem","Request"]',
    "acss.confidence.method": "predict_proba:max_class_probability",
    "acss.confidence.calibrated": "false",
}


class ProbabilityTestClassifier(ClassifierMixin, BaseEstimator):
    classes_ = np.asarray(["Change", "Incident", "Problem", "Request"])

    def predict_proba(self, texts):
        return np.tile([0.1, 0.7, 0.1, 0.1], (len(texts), 1))


def _pipeline():
    return Pipeline(
        [
            ("pii", PIIAnonymizer()),
            ("tfidf", TfidfVectorizer()),
            ("classifier", ProbabilityTestClassifier()),
        ]
    )


def _calibrated_pipeline(*, ensemble=False):
    labels = ("Change", "Incident", "Problem", "Request")
    texts, targets = [], []
    for label in labels:
        for index in range(10):
            texts.append(f"synthetic {label.lower()} categoryword{index % 3} item{index}")
            targets.append(label)
    model = CalibratedClassifierCV(
        estimator=Pipeline([
            ("pii", PIIAnonymizer()),
            ("features", FeatureUnion([
                ("word", TfidfVectorizer(ngram_range=(1, 2))),
                ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ])),
            ("classifier", LinearSVC(class_weight="balanced", random_state=42)),
        ]),
        method="sigmoid",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        ensemble=ensemble,
    )
    return model.fit(texts, targets)


def _configure_resolver(
    monkeypatch, tmp_path, *, tags=None, status="READY", model=None,
    serialization_format="skops", trusted_types=None,
):
    artifact = tmp_path / "model"
    artifact.mkdir()
    actual_tags = dict(TRUST_TAGS if tags is None else tags)
    default_trusted_types = (
        serving._CALIBRATED_SKOPS_TRUSTED_TYPES
        if actual_tags.get("acss.preprocessing.contract") == serving._CALIBRATED_PREPROCESSING_CONTRACT
        else ["ai_engine.classification.pii.anonymizer.PIIAnonymizer"]
    )
    (artifact / "MLmodel").write_text(
        yaml.safe_dump(
            {
                "flavors": {
                    "sklearn": {
                        "serialization_format": serialization_format,
                        "skops_trusted_types": default_trusted_types if trusted_types is None else trusted_types,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    actual_tags[serving.SOURCE_RUN_TAG] = "run-123"
    actual_tags[LOGGED_MODEL_ID_TAG] = "logged-model-123"
    version = SimpleNamespace(
        name="model-name",
        version="7",
        status=status,
        tags=actual_tags,
        run_id="run-123",
        source="models:/logged-model-123",
    )
    source_run_tags = dict(actual_tags)
    source_run_tags.pop(serving.SOURCE_RUN_TAG, None)
    source_run = SimpleNamespace(data=SimpleNamespace(tags=source_run_tags))

    class Client:
        def get_model_version(self, name, version_number):
            assert name == "model-name"
            assert version_number == "7"
            return version

        def get_model_version_by_alias(self, name, alias):
            assert name == "model-name"
            assert alias == "candidate-explicit"
            return version

        def get_run(self, run_id):
            assert run_id == "run-123"
            return source_run

    monkeypatch.setattr(serving, "configure_tracking", lambda: None)
    monkeypatch.setattr(serving, "MlflowClient", Client)
    monkeypatch.setattr(
        serving,
        "mlflow",
        SimpleNamespace(
            artifacts=SimpleNamespace(download_artifacts=lambda **_kwargs: str(artifact)),
            sklearn=SimpleNamespace(load_model=lambda *_args, **_kwargs: model or _pipeline()),
        ),
    )
    return version, source_run


@pytest.mark.parametrize("selection", [{"version": "7"}, {"alias": "candidate-explicit"}])
def test_resolver_returns_concrete_version_and_trusted_metadata(monkeypatch, tmp_path, selection):
    _configure_resolver(monkeypatch, tmp_path)
    resolved = serving.resolve_classification_model("model-name", **selection)
    assert resolved.version == "7"
    assert resolved.source_run_id == "run-123"
    assert resolved.dataset_version == "dataset-v1"
    assert resolved.confidence_method == "predict_proba:max_class_probability"
    assert resolved.confidence_calibrated is False
    assert resolved.calibration_reference is None


def test_production_resolver_checks_chapter35_promotion(monkeypatch, tmp_path):
    version, _ = _configure_resolver(monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(
        "mlops.mlflow.promotion.verify_promoted_champion_for_serving",
        lambda client, name, number, *, registered_version: calls.append(
            (name, number, registered_version)
        ),
    )
    resolved = serving.resolve_classification_model(
        "model-name", version="7", require_promoted_champion=True
    )
    assert resolved.version == "7"
    assert calls == [("model-name", "7", version)]


def test_production_resolver_rejects_candidate_alias(monkeypatch, tmp_path):
    _configure_resolver(monkeypatch, tmp_path)
    with pytest.raises(ModelResolutionError, match="only accepts the explicit champion"):
        serving.resolve_classification_model(
            "model-name",
            alias="candidate-explicit",
            require_promoted_champion=True,
        )


@pytest.mark.parametrize("invalid_source", ["models:/different-model", ""])
def test_production_resolver_rejects_logged_model_source_mismatch(
    monkeypatch, tmp_path, invalid_source
):
    version, _ = _configure_resolver(monkeypatch, tmp_path)
    version.source = invalid_source
    monkeypatch.setattr(
        "mlops.mlflow.promotion.verify_promoted_champion_for_serving",
        lambda *_args, **_kwargs: None,
    )
    with pytest.raises(ModelResolutionError, match="logged-model identity"):
        serving.resolve_classification_model(
            "model-name", version="7", require_promoted_champion=True
        )


def test_resolver_rejects_unready_version(monkeypatch, tmp_path):
    _configure_resolver(monkeypatch, tmp_path, status="PENDING")
    with pytest.raises(ModelResolutionError, match="not ready"):
        serving.resolve_classification_model("model-name", version="7")


def test_resolver_rejects_version_missing_from_registry(monkeypatch):
    from mlflow.exceptions import MlflowException

    class MissingClient:
        def get_model_version(self, *_args):
            raise MlflowException("not found")

    monkeypatch.setattr(serving, "configure_tracking", lambda: None)
    monkeypatch.setattr(serving, "MlflowClient", MissingClient)
    with pytest.raises(ModelResolutionError, match="not found"):
        serving.resolve_classification_model("model-name", version="999")


def test_resolver_rejects_synthetic_provenance(monkeypatch, tmp_path):
    tags = dict(TRUST_TAGS, **{"acss.dataset.provenance": "synthetic"})
    _configure_resolver(monkeypatch, tmp_path, tags=tags)
    with pytest.raises(ModelResolutionError, match="Synthetic models"):
        serving.resolve_classification_model("model-name", version="7")


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("acss.confidence.method", "decision_function", "confidence semantics"),
        ("acss.preprocessing.contract", "raw-text:v2", "preprocessing contract"),
        ("acss.label.contract", "[]", "label contract"),
        ("acss.confidence.calibrated", "true", "calibration reference"),
    ],
)
def test_resolver_rejects_invalid_trust_metadata(monkeypatch, tmp_path, key, value, message):
    tags = dict(TRUST_TAGS)
    tags[key] = value
    _configure_resolver(monkeypatch, tmp_path, tags=tags)
    with pytest.raises(ModelResolutionError, match=message):
        serving.resolve_classification_model("model-name", version="7")


def test_resolver_rejects_metadata_changed_after_source_run(monkeypatch, tmp_path):
    _, source_run = _configure_resolver(monkeypatch, tmp_path)
    source_run.data.tags["acss.model.family"] = "different-family"
    with pytest.raises(ModelResolutionError, match="trust metadata do not match"):
        serving.resolve_classification_model("model-name", version="7")


@pytest.mark.parametrize(
    ("serialization_format", "trusted_types"),
    [
        ("pickle", ["ai_engine.classification.pii.anonymizer.PIIAnonymizer"]),
        ("skops", ["untrusted.custom.Type"]),
    ],
)
def test_resolver_rejects_untrusted_artifact_format_or_types(
    monkeypatch, tmp_path, serialization_format, trusted_types
):
    _configure_resolver(
        monkeypatch,
        tmp_path,
        serialization_format=serialization_format,
        trusted_types=trusted_types,
    )
    with pytest.raises(ModelLoadingError):
        serving.resolve_classification_model("model-name", version="7")


def test_resolver_rejects_pipeline_with_wrong_anonymizer(monkeypatch, tmp_path):
    model = Pipeline(
        [
            ("pii", "passthrough"),
            ("tfidf", TfidfVectorizer()),
            ("classifier", ProbabilityTestClassifier()),
        ]
    )
    _configure_resolver(monkeypatch, tmp_path, model=model)
    with pytest.raises(ModelLoadingError, match="untrusted PII transformer"):
        serving.resolve_classification_model("model-name", version="7")


def test_resolver_rejects_pipeline_with_obsolete_anonymizer_version(monkeypatch, tmp_path):
    model = _pipeline()
    model.named_steps["pii"]._anonymizer_version = "0.9.0"
    _configure_resolver(monkeypatch, tmp_path, model=model)
    with pytest.raises(ModelLoadingError, match="anonymizer version"):
        serving.resolve_classification_model("model-name", version="7")


def test_resolver_rejects_classifier_with_incompatible_labels(monkeypatch, tmp_path):
    class WrongLabelClassifier(ProbabilityTestClassifier):
        classes_ = np.asarray(["Incident", "Request"])

    model = Pipeline(
        [
            ("pii", PIIAnonymizer()),
            ("tfidf", TfidfVectorizer()),
            ("classifier", WrongLabelClassifier()),
        ]
    )
    _configure_resolver(monkeypatch, tmp_path, model=model)
    with pytest.raises(ModelLoadingError, match="labels do not match"):
        serving.resolve_classification_model("model-name", version="7")


def test_registry_mode_resolves_once_and_retains_concrete_version(monkeypatch):
    calls = []
    resolved = SimpleNamespace(
        model_name="configured-model",
        version="7",
        model_family="ProbabilityTestClassifier",
        provenance="approved-internal",
        dataset_version="dataset-v1",
        confidence_method="predict_proba:max_class_probability",
        confidence_calibrated=False,
        calibration_reference=None,
        source_run_id="run-123",
        anonymizer_version="1.0.0",
        model=_pipeline(),
    )

    def resolve(name, **selection):
        calls.append((name, selection))
        return resolved

    # MLflow mode implies production unless ACSS_ENVIRONMENT is explicit, and
    # production requires a monitoring API key. Supply a synthetic, non-real key
    # so this test exercises only deterministic alias-to-version resolution.
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "mlflow")
    monkeypatch.setenv(
        "ACSS_MONITORING_API_KEY", "synthetic-monitoring-key-with-enough-entropy-123"
    )
    monkeypatch.setenv("ACSS_MODEL_NAME", "configured-model")
    monkeypatch.delenv("ACSS_MODEL_VERSION", raising=False)
    monkeypatch.setenv("ACSS_MODEL_ALIAS", "champion")
    monkeypatch.setattr(model_lifecycle, "resolve_classification_model", resolve)
    service = model_lifecycle.build_classification_service_from_environment()
    assert service._classifier.metadata.model_version == "7"
    assert service._classifier.metadata.artifact_source == "mlflow"
    assert calls == [("configured-model", {
        "version": None,
        "alias": "champion",
        "allow_synthetic": False,
        "require_promoted_champion": True,
    })]


def test_classifier_mode_must_be_explicit_and_does_not_default_to_dummy(monkeypatch):
    monkeypatch.delenv("ACSS_CLASSIFIER_MODE", raising=False)
    with pytest.raises(ModelResolutionError, match="must explicitly select"):
        model_lifecycle.build_classification_service_from_environment()


def test_startup_failure_keeps_liveness_but_fails_readiness_and_has_no_fallback(monkeypatch):
    def fail():
        raise RuntimeError("private model loading detail")

    monkeypatch.setattr("backend.app.main.build_classification_service_from_environment", fail)

    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
        assert client.get("/health/ready").status_code == 503
        response = client.post("/api/v1/ai/classify", json={"text": "synthetic"})
        assert response.status_code == 503
        assert response.json() == {"detail": "Classifier is not ready"}
        assert "private model loading detail" not in response.text
    assert app.state.classification_service is None
    assert app.state.classification_ready is False


def test_startup_readiness_becomes_true_for_explicit_development_mode(monkeypatch):
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    with TestClient(app) as client:
        assert client.get("/health/live").json() == {"status": "live"}
        assert client.get("/health/ready").json() == {"status": "ready"}
        response = client.post("/api/v1/ai/classify", json={"text": "synthetic"})
        assert response.status_code == 200
        assert response.json()["model_name"] == "acss-synthetic-dummy"


def _calibrated_trust_tags():
    return dict(TRUST_TAGS, **{
        "acss.model.family": "LinearSVC",
        "acss.preprocessing.contract": serving._CALIBRATED_PREPROCESSING_CONTRACT,
        "acss.confidence.calibrated": "true",
        "acss.confidence.calibration_reference": "train-only:synthetic-test-reference",
        "acss.confidence.calibration.method": "sigmoid",
        "acss.confidence.calibration.strategy": "stratified_kfold_oof:5:seed42:train_only",
        "acss.confidence.calibration.empirical_status": "quality_not_certified_validation_diagnostic_only",
    })


def test_resolver_accepts_explicitly_tagged_calibrated_full_pipeline(monkeypatch, tmp_path):
    _configure_resolver(
        monkeypatch, tmp_path, tags=_calibrated_trust_tags(), model=_calibrated_pipeline()
    )
    resolved = serving.resolve_classification_model("model-name", version="7")
    assert resolved.confidence_calibrated is True
    assert resolved.calibration_reference == "train-only:synthetic-test-reference"
    assert isinstance(resolved.model, CalibratedClassifierCV)
    assert resolved.model.estimator.named_steps["pii"].version == "1.0.0"


def test_resolver_rejects_calibrated_model_with_different_procedure(monkeypatch, tmp_path):
    _configure_resolver(
        monkeypatch, tmp_path, tags=_calibrated_trust_tags(),
        model=_calibrated_pipeline(ensemble=True),
    )
    with pytest.raises(ModelLoadingError, match="calibration procedure"):
        serving.resolve_classification_model("model-name", version="7")


def test_resolver_rejects_calibrated_artifact_with_extra_skops_type(monkeypatch, tmp_path):
    _configure_resolver(
        monkeypatch,
        tmp_path,
        tags=_calibrated_trust_tags(),
        model=_calibrated_pipeline(),
        trusted_types=[*serving._CALIBRATED_SKOPS_TRUSTED_TYPES, "unreviewed.Type"],
    )
    with pytest.raises(ModelLoadingError, match="trust policy"):
        serving.resolve_classification_model("model-name", version="7")


def test_resolver_rejects_inconsistent_calibration_metadata(monkeypatch, tmp_path):
    _, source_run = _configure_resolver(monkeypatch, tmp_path, tags=_calibrated_trust_tags())
    source_run.data.tags["acss.confidence.calibration.method"] = "isotonic"
    with pytest.raises(ModelResolutionError, match="metadata is incomplete"):
        serving.resolve_classification_model("model-name", version="7")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("acss.confidence.calibration.method", "isotonic"),
        ("acss.confidence.calibration.strategy", "validation-fit"),
        ("acss.confidence.calibration.empirical_status", "production-approved"),
    ],
)
def test_resolver_rejects_calibration_protocol_tag_drift(monkeypatch, tmp_path, key, value):
    tags = _calibrated_trust_tags()
    tags[key] = value
    _configure_resolver(monkeypatch, tmp_path, tags=tags)
    with pytest.raises(ModelResolutionError, match="approved calibration protocol"):
        serving.resolve_classification_model("model-name", version="7")
