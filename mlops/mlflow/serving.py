"""Explicit, provenance-checked resolution for classification model serving."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.pipeline import Pipeline
import yaml

from ai_engine.classification.inference import ModelLoadingError, ModelResolutionError
from ai_engine.classification.pii.anonymizer import (
    ANONYMIZER_VERSION,
    PIIAnonymizer,
)
from mlops.mlflow.registry import SOURCE_RUN_TAG, configure_tracking


_TRUSTED_PII_TYPE = "ai_engine.classification.pii.anonymizer.PIIAnonymizer"


@dataclass(frozen=True)
class ResolvedClassificationModel:
    """Loaded complete pipeline with its Registry provenance."""

    model_name: str
    version: str
    source_run_id: str
    provenance: str
    model_family: str
    anonymizer_version: str
    model: Pipeline


def resolve_classification_model(
    model_name: str,
    *,
    version: int | str | None = None,
    alias: str | None = None,
    allow_synthetic: bool = False,
    expected_anonymizer_version: str = ANONYMIZER_VERSION,
) -> ResolvedClassificationModel:
    """Resolve exactly the requested version or alias and load its full pipeline.

    No implicit alias selection or fallback is performed. Synthetic models are
    rejected unless the caller opts into them explicitly for a controlled test.
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("model_name is required")
    if (version is None) == (alias is None):
        raise ValueError("Specify exactly one of version or alias")
    if version is not None and (isinstance(version, bool) or not str(version).isdigit()):
        raise ValueError("version must be a positive model version number")
    if alias is not None and (not isinstance(alias, str) or not alias.strip()):
        raise ValueError("alias must be a non-empty string")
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

    tags = registered.tags
    source_run_id = tags.get(SOURCE_RUN_TAG) or getattr(registered, "run_id", None)
    provenance = tags.get("acss.dataset.provenance")
    family = tags.get("acss.model.family")
    anonymizer_version = tags.get("acss.anonymizer.version")
    if not source_run_id or not provenance or not family or not anonymizer_version:
        raise ModelResolutionError("Model version is missing required provenance metadata")
    if anonymizer_version != expected_anonymizer_version:
        raise ModelResolutionError("Model uses an unsupported PII anonymizer version")
    try:
        source_run = client.get_run(source_run_id)
    except MlflowException:
        raise ModelResolutionError("Model source run could not be resolved") from None
    if source_run.data.tags.get("acss.dataset.provenance") != provenance:
        raise ModelResolutionError("Model and source run provenance do not match")
    if provenance.casefold() == "synthetic" and not allow_synthetic:
        raise ModelResolutionError("Synthetic models require explicit test-only opt-in")

    try:
        model_directory = mlflow.artifacts.download_artifacts(
            artifact_uri=f"models:/{model_name}/{registered.version}"
        )
        model_metadata = yaml.safe_load(
            Path(model_directory, "MLmodel").read_text(encoding="utf-8")
        )
        sklearn_flavor = model_metadata.get("flavors", {}).get("sklearn", {})
        if sklearn_flavor.get("serialization_format") != "skops":
            raise ModelLoadingError("Registered model does not use the approved skops format")
        trusted_types = sklearn_flavor.get("skops_trusted_types") or []
        if trusted_types != [_TRUSTED_PII_TYPE]:
            raise ModelLoadingError("Registered model has an unapproved skops trust policy")
        model = mlflow.sklearn.load_model(
            f"models:/{model_name}/{registered.version}"
        )
    except (ModelResolutionError, ModelLoadingError):
        raise
    except Exception:
        raise ModelLoadingError("Registered classification pipeline could not be loaded") from None
    if not isinstance(model, Pipeline) or "pii" not in model.named_steps:
        raise ModelLoadingError("Registered artifact is not a complete classification pipeline")
    anonymizer = model.named_steps["pii"]
    if not isinstance(anonymizer, PIIAnonymizer):
        raise ModelLoadingError("Registered pipeline contains an untrusted PII transformer")
    if anonymizer.version != expected_anonymizer_version:
        raise ModelLoadingError("Loaded pipeline anonymizer version does not match Registry metadata")

    return ResolvedClassificationModel(
        model_name=model_name,
        version=str(registered.version),
        source_run_id=str(source_run_id),
        provenance=provenance,
        model_family=family,
        anonymizer_version=anonymizer_version,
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
