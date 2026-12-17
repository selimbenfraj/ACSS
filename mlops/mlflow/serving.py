"""Explicit, provenance-checked resolution for classification model serving."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re
from typing import Any, Mapping
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC
import yaml

from ai_engine.classification.inference import ModelLoadingError, ModelResolutionError
from ai_engine.classification.pii.anonymizer import (
    ANONYMIZER_VERSION,
    PIIAnonymizer,
)
from mlops.mlflow.registry import LOGGED_MODEL_ID_TAG, SOURCE_RUN_TAG, configure_tracking
from mlops.mlflow.recovery import sha256_file


_TRUSTED_PII_TYPE = "ai_engine.classification.pii.anonymizer.PIIAnonymizer"
_CALIBRATED_SKOPS_TRUSTED_TYPES = [
    _TRUSTED_PII_TYPE,
    "sklearn.calibration._CalibratedClassifier",
    "sklearn.calibration._SigmoidCalibration",
    "sklearn.model_selection._split.StratifiedKFold",
]
_PREPROCESSING_CONTRACT = "pii>tfidf>classifier:v1"
_CALIBRATED_PREPROCESSING_CONTRACT = "pii>features>linearsvc>calibrated_cv_sigmoid:v1"
_CONFIDENCE_METHOD = "predict_proba:max_class_probability"
_CALIBRATION_STRATEGY = "stratified_kfold_oof:5:seed42:train_only"
_CALIBRATION_EMPIRICAL_STATUS = "quality_not_certified_validation_diagnostic_only"
_LABEL_CONTRACT = "[\"Change\",\"Incident\",\"Problem\",\"Request\"]"
_EXPECTED_LABELS = frozenset(json.loads(_LABEL_CONTRACT))
_TRUSTED_METADATA_KEYS = (
    "acss.component",
    "acss.task",
    "acss.dataset.provenance",
    "acss.dataset.version",
    "acss.model.family",
    "acss.anonymizer.version",
    "acss.preprocessing.contract",
    "acss.label.contract",
    "acss.confidence.method",
    "acss.confidence.calibrated",
)


def check_dependency_compatibility(
    tags: Mapping[str, str], expected_versions: Mapping[str, str]
) -> None:
    """Require recorded version tags to match the caller-supplied expectations."""
    dependency_tags = {
        "python": "acss.runtime.python",
        "scikit-learn": "acss.runtime.sklearn",
        "skops": "acss.runtime.skops",
    }
    for name, expected_version in expected_versions.items():
        tag_name = dependency_tags.get(name)
        if tag_name is None:
            raise ModelLoadingError(f"Unsupported dependency check for {name!r}")
        observed = tags.get(tag_name)
        if not isinstance(observed, str) or not observed.strip():
            raise ModelLoadingError(f"Model has no recorded version for dependency {name!r}")
        if observed.strip() != str(expected_version).strip():
            raise ModelLoadingError(
                f"Model dependency {name!r} version does not match the expected version"
            )


def verify_artifact_integrity(
    model_directory: str | Path, expected_sha256: str
) -> None:
    """Verify the serialized model digest before any deserialization occurs."""
    if (
        not isinstance(expected_sha256, str)
        or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256.strip())
    ):
        raise ModelLoadingError("Expected artifact SHA-256 is invalid")
    artifact = Path(model_directory, "model.skops")
    if not artifact.is_file():
        raise ModelLoadingError("Artifact file for hash verification is missing")
    if sha256_file(artifact).casefold() != expected_sha256.strip().casefold():
        raise ModelLoadingError("Artifact SHA-256 does not match the expected digest")


@dataclass(frozen=True)
class ResolvedClassificationModel:
    """Loaded complete pipeline with its Registry provenance."""

    model_name: str
    version: str
    source_run_id: str
    provenance: str
    model_family: str
    anonymizer_version: str
    dataset_version: str
    confidence_method: str
    confidence_calibrated: bool
    calibration_reference: str | None
    model: Any


def resolve_classification_model(
    model_name: str,
    *,
    version: int | str | None = None,
    alias: str | None = None,
    allow_synthetic: bool = False,
    require_promoted_champion: bool = False,
    expected_anonymizer_version: str = ANONYMIZER_VERSION,
    expected_artifact_sha256: str | None = None,
    expected_dependency_versions: Mapping[str, str] | None = None,
) -> ResolvedClassificationModel:
    """Resolve exactly the requested version or alias and load its full pipeline.

    No implicit alias selection or fallback is performed. Synthetic models are
    rejected unless the caller opts into them explicitly for a controlled test.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name is required")
    if (version is None) == (alias is None):
        raise ValueError("Specify exactly one of version or alias")
    if version is not None and (
        isinstance(version, bool)
        or not str(version).isdigit()
        or int(version) < 1
    ):
        raise ValueError("version must be a positive model version number")
    if alias is not None and (not isinstance(alias, str) or not alias.strip()):
        raise ValueError("alias must be a non-empty string")
    if require_promoted_champion and alias is not None and alias != "champion":
        raise ModelResolutionError("Production serving only accepts the explicit champion alias")
    if not isinstance(expected_anonymizer_version, str) or not expected_anonymizer_version:
        raise ValueError("expected_anonymizer_version is required")

    configure_tracking()
    client = MlflowClient()
    try:
        registered = (
            client.get_model_version(model_name, str(version))
            if version is not None
            else client.get_model_version_by_alias(model_name, alias)
        )
    except MlflowException:
        raise ModelResolutionError("Requested registered model version or alias was not found") from None

    status = getattr(registered.status, "name", str(registered.status)).upper()
    if status != "READY":
        raise ModelResolutionError(f"Requested model version is not ready (status={status})")

    if require_promoted_champion:
        from mlops.mlflow.promotion import verify_promoted_champion_for_serving

        try:
            verify_promoted_champion_for_serving(
                client,
                model_name,
                str(registered.version),
                registered_version=registered,
            )
        except Exception:
            raise ModelResolutionError(
                "Requested model version lacks valid Chapter 35 serving authorization"
            ) from None

    tags = registered.tags
    source_run_id = tags.get(SOURCE_RUN_TAG) or getattr(registered, "run_id", None)
    provenance = tags.get("acss.dataset.provenance")
    family = tags.get("acss.model.family")
    anonymizer_version = tags.get("acss.anonymizer.version")
    if not source_run_id or not provenance or not family or not anonymizer_version:
        raise ModelResolutionError("Model version is missing required provenance metadata")
    if require_promoted_champion:
        logged_model_id = tags.get(LOGGED_MODEL_ID_TAG)
        if (
            not isinstance(logged_model_id, str)
            or not logged_model_id
            or str(getattr(registered, "run_id", "")) != str(source_run_id)
            or getattr(registered, "source", None) != f"models:/{logged_model_id}"
        ):
            raise ModelResolutionError(
                "Promoted model source does not match its registered logged-model identity"
            )
    if anonymizer_version != expected_anonymizer_version:
        raise ModelResolutionError("Model uses an unsupported PII anonymizer version")
    if provenance.casefold() == "synthetic" and not allow_synthetic:
        raise ModelResolutionError("Synthetic models require explicit test-only opt-in")
    try:
        source_run = client.get_run(source_run_id)
    except MlflowException:
        raise ModelResolutionError("Model source run could not be resolved") from None
    run_tags = source_run.data.tags
    if any(not isinstance(tags.get(key), str) or not tags[key] for key in _TRUSTED_METADATA_KEYS):
        raise ModelResolutionError("Model version is missing required serving metadata")
    if any(tags.get(key) != run_tags.get(key) for key in _TRUSTED_METADATA_KEYS):
        raise ModelResolutionError("Model and source run trust metadata do not match")
    if tags["acss.component"] != "classification" or tags["acss.task"] != "multilingual_type":
        raise ModelResolutionError("Registered model does not match the classification task contract")
    preprocessing_contract = tags["acss.preprocessing.contract"]
    if preprocessing_contract not in {
        _PREPROCESSING_CONTRACT,
        _CALIBRATED_PREPROCESSING_CONTRACT,
    }:
        raise ModelResolutionError("Registered model uses an unsupported preprocessing contract")
    if tags["acss.label.contract"] != _LABEL_CONTRACT:
        raise ModelResolutionError("Registered model uses an unsupported label contract")
    if tags["acss.confidence.method"] != _CONFIDENCE_METHOD:
        raise ModelResolutionError("Registered model uses unsupported confidence semantics")
    calibration_tag = tags["acss.confidence.calibrated"].casefold()
    if calibration_tag not in {"true", "false"}:
        raise ModelResolutionError("Registered model has invalid confidence calibration metadata")
    calibration_reference = tags.get("acss.confidence.calibration_reference")
    if calibration_reference != run_tags.get("acss.confidence.calibration_reference"):
        raise ModelResolutionError("Model and source run calibration metadata do not match")
    if calibration_tag == "true" and not calibration_reference:
        raise ModelResolutionError("Calibrated confidence metadata requires a calibration reference")
    if calibration_tag == "true":
        calibration_fields = (
            "acss.confidence.calibration.method",
            "acss.confidence.calibration.strategy",
            "acss.confidence.calibration.empirical_status",
        )
        invalid_calibration_fields = [
            key for key in calibration_fields
            if (
            not isinstance(tags.get(key), str)
            or not tags[key]
            or tags.get(key) != run_tags.get(key)
            )
        ]
        if invalid_calibration_fields:
            raise ModelResolutionError(
                "Calibrated confidence metadata is incomplete or inconsistent: "
                + ", ".join(invalid_calibration_fields)
            )
    if preprocessing_contract == _CALIBRATED_PREPROCESSING_CONTRACT and (
        calibration_tag != "true"
        or tags.get("acss.confidence.calibration.method") != "sigmoid"
        or tags.get("acss.confidence.calibration.strategy") != _CALIBRATION_STRATEGY
        or tags.get("acss.confidence.calibration.empirical_status")
        != _CALIBRATION_EMPIRICAL_STATUS
    ):
        raise ModelResolutionError("Calibrated model metadata does not match the approved calibration protocol")
    if (
        calibration_tag == "true"
        and preprocessing_contract != _CALIBRATED_PREPROCESSING_CONTRACT
    ):
        raise ModelResolutionError("Calibrated confidence requires the calibrated pipeline contract")
    if tags["acss.dataset.provenance"] != provenance:
        raise ModelResolutionError("Model and source run provenance do not match")

    if expected_dependency_versions:
        check_dependency_compatibility(tags, expected_dependency_versions)

    expected_hash = expected_artifact_sha256
    if expected_hash is None and require_promoted_champion:
        expected_hash = tags.get("acss.artifact.sha256")

    try:
        model_directory = mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{model_name}/{registered.version}"
        )
        if expected_hash is not None:
            verify_artifact_integrity(model_directory, expected_hash)
        model_metadata = yaml.safe_load(
            Path(model_directory, "MLmodel").read_text(encoding="utf-8")
        )
        sklearn_flavor = model_metadata.get("flavors", {}).get("sklearn", {})
        if sklearn_flavor.get("serialization_format") != "skops":
            raise ModelLoadingError("Registered model does not use the approved skops format")
        trusted_types = sklearn_flavor.get("skops_trusted_types") or []
        expected_trusted_types = (
            _CALIBRATED_SKOPS_TRUSTED_TYPES
            if preprocessing_contract == _CALIBRATED_PREPROCESSING_CONTRACT
            else [_TRUSTED_PII_TYPE]
        )
        if trusted_types != expected_trusted_types:
            raise ModelLoadingError("Registered model has an unapproved skops trust policy")
        model = mlflow.sklearn.load_model(
            f"models:/{model_name}/{registered.version}"
        )
    except (ModelResolutionError, ModelLoadingError):
        raise
    except Exception:
        raise ModelLoadingError("Registered classification pipeline could not be loaded") from None
    base_pipeline: Pipeline
    estimator: Any
    if preprocessing_contract == _CALIBRATED_PREPROCESSING_CONTRACT:
        if not isinstance(model, CalibratedClassifierCV):
            raise ModelLoadingError("Registered artifact does not match the calibrated model contract")
        if model.method != "sigmoid" or model.ensemble is not False:
            raise ModelLoadingError("Registered calibration procedure does not match the approved contract")
        cv = model.cv
        if (
            not isinstance(cv, StratifiedKFold)
            or cv.n_splits != 5
            or cv.shuffle is not True
            or cv.random_state != 42
            or len(getattr(model, "calibrated_classifiers_", ())) != 1
        ):
            raise ModelLoadingError("Registered calibration folds do not match the approved contract")
        base_pipeline = model.estimator
        if not isinstance(base_pipeline, Pipeline) or tuple(base_pipeline.named_steps) != (
            "pii", "features", "classifier"
        ):
            raise ModelLoadingError(
                "Calibrated model does not contain the approved full preprocessing pipeline"
            )
        features = base_pipeline.named_steps["features"]
        if not isinstance(features, FeatureUnion) or tuple(
            name for name, _ in features.transformer_list
        ) != ("word", "char") or any(
            not isinstance(vectorizer, TfidfVectorizer)
            for _, vectorizer in features.transformer_list
        ):
            raise ModelLoadingError(
                "Calibrated model features do not match the approved word/character contract"
            )
        estimator = base_pipeline.named_steps["classifier"]
        if not isinstance(estimator, LinearSVC):
            raise ModelLoadingError("Calibrated base estimator is not the approved LinearSVC family")
    else:
        if not isinstance(model, Pipeline) or "pii" not in model.named_steps:
            raise ModelLoadingError("Registered artifact is not a complete classification pipeline")
        if tuple(model.named_steps) != ("pii", "tfidf", "classifier"):
            raise ModelLoadingError("Registered pipeline steps do not match the approved preprocessing contract")
        base_pipeline = model
        if not isinstance(base_pipeline.named_steps["tfidf"], TfidfVectorizer):
            raise ModelLoadingError("Registered pipeline does not contain the approved TF-IDF transformer")
        estimator = base_pipeline.named_steps["classifier"]

    anonymizer = base_pipeline.named_steps["pii"]
    if not isinstance(anonymizer, PIIAnonymizer):
        raise ModelLoadingError("Registered pipeline contains an untrusted PII transformer")
    if anonymizer.version != expected_anonymizer_version:
        raise ModelLoadingError("Loaded pipeline anonymizer version does not match Registry metadata")
    from sklearn.base import ClassifierMixin

    if not isinstance(estimator, ClassifierMixin):
        raise ModelLoadingError("Registered base estimator is not a supported classifier")
    probability_estimator = model if preprocessing_contract == _CALIBRATED_PREPROCESSING_CONTRACT else estimator
    if not callable(getattr(probability_estimator, "predict_proba", None)):
        raise ModelLoadingError("Registered classifier does not support the approved confidence contract")
    classes = getattr(probability_estimator, "classes_", None)
    if classes is None or {str(label) for label in classes} != _EXPECTED_LABELS:
        raise ModelLoadingError("Registered classifier labels do not match the label contract")
    family = tags["acss.model.family"]
    estimator_name = type(estimator).__name__
    if family != estimator_name:
        raise ModelLoadingError("Registered model family metadata does not match its estimator")

    return ResolvedClassificationModel(
        model_name=model_name,
        version=str(registered.version),
        source_run_id=str(source_run_id),
        provenance=provenance,
        model_family=family,
        anonymizer_version=anonymizer_version,
        dataset_version=tags["acss.dataset.version"],
        confidence_method=tags["acss.confidence.method"],
        confidence_calibrated=calibration_tag == "true",
        calibration_reference=calibration_reference,
        model=model,
    )


def predict_resolved_model(resolved: ResolvedClassificationModel, text: str) -> str:
    """Predict without logging text or returning input-bearing exceptions."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    try:
        prediction: Any = resolved.model.predict([text])[0]
    except Exception:
        raise ModelResolutionError("Classification prediction failed") from None
    return str(prediction)
