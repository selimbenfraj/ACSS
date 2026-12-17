"""Fail-closed loader for the locally retained Chapter 33 dev candidate."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
from typing import Any

import numpy as np
import skops.io as sio
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from ai_engine.classification.calibration import CALIBRATED_SKOPS_TRUSTED_TYPES
from ai_engine.classification.inference import ModelLoadingError
from ai_engine.classification.pii.anonymizer import ANONYMIZER_VERSION, PIIAnonymizer


LABEL_ORDER = ("Change", "Incident", "Problem", "Request")
CHAPTER33_RUN_ID = "d7d85e5c50c044c79d08c8d14bb1422e"
MODEL_NAME = "acss-classification-chapter33-calibrated-local"
_CALIBRATION_STRATEGY = "stratified_kfold_oof:5:seed42:train_only"


@dataclass(frozen=True)
class LocalCandidate:
    model: Any
    model_name: str
    model_version: str
    model_family: str
    source_run_id: str
    dataset_provenance: str
    dataset_version: str
    anonymizer_version: str
    confidence_method: str
    calibration_reference: str
    artifact_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_chapter33_evidence(directory: Path, expected_sha256: str) -> dict[str, Any]:
    try:
        freeze = json.loads((directory / "pretest_freeze.json").read_text(encoding="utf-8"))
        final = json.loads((directory / "final_test_metrics.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ModelLoadingError("Candidate provenance or final evaluation evidence is unavailable") from None
    if not isinstance(freeze, dict) or not isinstance(final, dict):
        raise ModelLoadingError("Candidate provenance or final evaluation evidence is invalid")
    artifact = freeze.get("artifact")
    if (
        freeze.get("chapter") != 33
        or freeze.get("state") != "frozen_before_test_access"
        or freeze.get("test_accessed") is not False
        or freeze.get("dataset_name") != "multilingual-customer-support-tickets"
        or str(freeze.get("dataset_version")) != "8"
        or freeze.get("dataset_provenance") != "project-owner-approved-internal-academic-experiment"
        or freeze.get("license_status") != "UNKNOWN / UNVERIFIED"
        or freeze.get("redistribution_status") != "NOT APPROVED"
        or freeze.get("label_order") != list(LABEL_ORDER)
        or freeze.get("anonymizer_version") != ANONYMIZER_VERSION
        or not isinstance(artifact, dict)
        or artifact.get("format") != "skops"
        or artifact.get("sha256") != expected_sha256
        or artifact.get("explicitly_trusted_types") != list(CALIBRATED_SKOPS_TRUSTED_TYPES)
        or artifact.get("untrusted_types") != list(CALIBRATED_SKOPS_TRUSTED_TYPES)
    ):
        raise ModelLoadingError("Candidate provenance does not match the Chapter 33 contract")
    calibration = freeze.get("calibration")
    if (
        not isinstance(calibration, dict)
        or calibration.get("method") != "sigmoid"
        or calibration.get("strategy") != _CALIBRATION_STRATEGY
        or calibration.get("fit_partition") != "train_only"
        or calibration.get("preprocessing_inside_each_fold") is not True
        or calibration.get("folds") != 5
        or calibration.get("random_seed") != 42
        or calibration.get("ensemble") is not False
    ):
        raise ModelLoadingError("Candidate calibration protocol is inconsistent")
    runtime = freeze.get("runtime_versions")
    if not isinstance(runtime, dict):
        raise ModelLoadingError("Candidate dependency provenance is missing")
    for distribution, key in (("scikit-learn", "scikit-learn"), ("skops", "skops"), ("numpy", "numpy")):
        try:
            observed = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            raise ModelLoadingError("Candidate runtime dependency is unavailable") from None
        if runtime.get(key) != observed:
            raise ModelLoadingError("Candidate runtime dependency versions are incompatible")
    if freeze.get("python_version") != platform.python_version():
        raise ModelLoadingError("Candidate Python runtime version is incompatible")

    metrics = final.get("metrics")
    if (
        final.get("split") != "test"
        or final.get("evaluation_count") != 1
        or final.get("selection_or_calibration_used") is not False
        or not isinstance(metrics, dict)
        or metrics.get("labels") != list(LABEL_ORDER)
    ):
        raise ModelLoadingError("Candidate final-test evidence does not match its frozen protocol")
    for metric in ("accuracy", "f1_macro", "f1_weighted"):
        value = metrics.get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 1:
            raise ModelLoadingError("Candidate final-test metrics are invalid")
    return freeze


def _validate_model(model: Any) -> None:
    if not isinstance(model, CalibratedClassifierCV):
        raise ModelLoadingError("Candidate artifact is not the calibrated Chapter 33 estimator")
    cv = model.cv
    if (
        model.method != "sigmoid"
        or model.ensemble is not False
        or not isinstance(cv, StratifiedKFold)
        or cv.n_splits != 5
        or cv.shuffle is not True
        or cv.random_state != 42
        or len(getattr(model, "calibrated_classifiers_", ())) != 1
    ):
        raise ModelLoadingError("Candidate calibration structure is not supported")
    pipeline = model.estimator
    if not isinstance(pipeline, Pipeline) or tuple(pipeline.named_steps) != ("pii", "features", "classifier"):
        raise ModelLoadingError("Candidate preprocessing pipeline is incompatible")
    if not isinstance(pipeline.named_steps["pii"], PIIAnonymizer) or pipeline.named_steps["pii"].version != ANONYMIZER_VERSION:
        raise ModelLoadingError("Candidate anonymizer is incompatible")
    features = pipeline.named_steps["features"]
    if not isinstance(features, FeatureUnion) or tuple(name for name, _ in features.transformer_list) != ("word", "char"):
        raise ModelLoadingError("Candidate feature contract is incompatible")
    if any(not isinstance(vectorizer, TfidfVectorizer) for _, vectorizer in features.transformer_list):
        raise ModelLoadingError("Candidate feature transformers are not trusted TF-IDF components")
    if not isinstance(pipeline.named_steps["classifier"], LinearSVC):
        raise ModelLoadingError("Candidate base classifier is incompatible")
    classes = tuple(str(value) for value in getattr(model, "classes_", ()))
    if classes != LABEL_ORDER or not callable(getattr(model, "predict_proba", None)):
        raise ModelLoadingError("Candidate label or probability contract is incompatible")


def load_chapter33_candidate(
    model_path: Path | None, *, expected_sha256: str | None
) -> LocalCandidate:
    """Hash-check then deserialize one explicit local artifact with skops allowlisting."""
    if model_path is None or not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ModelLoadingError("Candidate artifact path and SHA-256 are required")
    if model_path.expanduser().is_symlink():
        raise ModelLoadingError("Candidate artifact symlinks are not allowed")
    path = model_path.expanduser().resolve()
    if not path.is_file() or path.name != "selected_pipeline.skops":
        raise ModelLoadingError("Explicit Chapter 33 skops artifact is unavailable")
    if _sha256(path).casefold() != expected_sha256.casefold():
        raise ModelLoadingError("Candidate artifact SHA-256 verification failed")
    freeze = _require_chapter33_evidence(path.parent, expected_sha256.casefold())
    try:
        if sorted(sio.get_untrusted_types(file=path)) != sorted(CALIBRATED_SKOPS_TRUSTED_TYPES):
            raise ModelLoadingError("Candidate skops artifact has an unapproved trusted-type list")
        model = sio.load(path, trusted=list(CALIBRATED_SKOPS_TRUSTED_TYPES))
        _validate_model(model)
        probabilities = np.asarray(model.predict_proba(["synthetic candidate input contract probe"]))
        if (
            probabilities.shape != (1, len(LABEL_ORDER))
            or not np.isfinite(probabilities).all()
            or (probabilities < 0.0).any()
            or (probabilities > 1.0).any()
            or not np.isclose(float(probabilities.sum()), 1.0, rtol=1e-6, atol=1e-8)
        ):
            raise ModelLoadingError("Candidate probability output does not match the serving contract")
    except ModelLoadingError:
        raise
    except Exception:
        raise ModelLoadingError("Candidate skops artifact could not be loaded safely") from None
    calibration = freeze["calibration"]
    return LocalCandidate(
        model=model,
        model_name=MODEL_NAME,
        model_version="local-1",
        model_family="LinearSVC",
        source_run_id=CHAPTER33_RUN_ID,
        dataset_provenance=freeze["dataset_provenance"],
        dataset_version=f"kaggle-v{freeze['dataset_version']}-derived-splits-v1",
        anonymizer_version=freeze["anonymizer_version"],
        confidence_method="predict_proba:max_class_probability",
        calibration_reference=f"{calibration['strategy']}:{freeze['training_data_fingerprint']}",
        artifact_sha256=expected_sha256.casefold(),
    )
