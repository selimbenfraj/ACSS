"""Explicit classifier construction and process-local model lifecycle."""

from __future__ import annotations

from ai_engine.classification.inference import ModelLoadingError, ModelResolutionError
from backend.app.config import ACSSSettings, ConfigurationError
from mlops.mlflow.serving import resolve_classification_model
from backend.app.services.classification_service import (
    ClassifierMetadata,
    ClassificationService,
)
from backend.app.services.sklearn_classifier import SklearnClassifierAdapter


def build_classification_service_from_environment(
    settings: ACSSSettings | None = None,
) -> ClassificationService:
    """Build the configured classifier; never silently fall back between modes."""
    settings = settings or ACSSSettings.from_environment()
    try:
        settings.validate()
    except ConfigurationError as exc:
        raise ModelResolutionError(str(exc)) from None
    mode = settings.classifier_mode or ""
    if mode == "development":
        from backend.app.api.dependencies import SyntheticClassifier

        return ClassificationService(SyntheticClassifier())
    if mode == "development_candidate":
        from backend.app.services.local_candidate import load_chapter33_candidate

        resolved = load_chapter33_candidate(
            settings.candidate_model_path,
            expected_sha256=settings.candidate_model_sha256,
        )
        metadata = ClassifierMetadata(
            model_name=resolved.model_name,
            model_version=resolved.model_version,
            model_family=resolved.model_family,
            dataset_provenance=resolved.dataset_provenance,
            dataset_version=resolved.dataset_version,
            artifact_source="local",
            confidence_method=resolved.confidence_method,
            confidence_calibrated=True,
            development_only=False,
            source_run_id=resolved.source_run_id,
            anonymizer_version=resolved.anonymizer_version,
            calibration_reference=resolved.calibration_reference,
            release_status="development_candidate",
        )
        return ClassificationService(SklearnClassifierAdapter(resolved.model, metadata))
    if mode != "mlflow":
        raise ModelResolutionError("ACSS_CLASSIFIER_MODE must explicitly select a supported classifier mode")

    model_name = settings.model_name or ""
    version = settings.model_version
    alias = settings.model_alias
    resolved = resolve_classification_model(
        model_name,
        version=version,
        alias=alias,
        allow_synthetic=False,
        require_promoted_champion=True,
    )
    # Alias resolution happens once here. The adapter and service retain the
    # concrete version, so request handling never resolves aliases or retries.
    metadata = ClassifierMetadata(
        model_name=resolved.model_name,
        model_version=str(resolved.version),
        model_family=resolved.model_family,
        dataset_provenance=resolved.provenance,
        dataset_version=resolved.dataset_version,
        artifact_source="mlflow",
        confidence_method=resolved.confidence_method,
        confidence_calibrated=resolved.confidence_calibrated,
        development_only=False,
        source_run_id=resolved.source_run_id,
        anonymizer_version=resolved.anonymizer_version,
        calibration_reference=resolved.calibration_reference,
        release_status="production_approved",
    )
    try:
        classifier = SklearnClassifierAdapter(resolved.model, metadata)
    except Exception:
        raise ModelLoadingError("Resolved model is incompatible with the serving contract") from None
    return ClassificationService(classifier)
