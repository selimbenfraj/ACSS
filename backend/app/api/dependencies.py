"""Injectable dependencies for API routes."""

import hashlib
import hmac

from fastapi import Header, HTTPException, Request

from backend.app.config import ACSSSettings
from backend.app.services.classification_service import (
    ClassificationService,
    ClassifierMetadata,
    ClassifierOutput,
)
from backend.app.monitoring.runtime import MonitoringRequestContext, MonitoringRuntime


def _environment_name() -> str:
    return ACSSSettings.from_environment().environment


def validate_monitoring_auth_configuration(settings: ACSSSettings | None = None) -> None:
    """Fail startup if production monitoring endpoints have no API key."""
    try:
        (settings or ACSSSettings.from_environment()).validate()
    except ValueError as exc:
        raise RuntimeError(str(exc)) from None


def require_monitoring_auth(
    x_acss_monitoring_key: str | None = Header(default=None),
    request: Request = None,  # type: ignore[assignment]
) -> None:
    """Require the configured monitoring key; development may remain local-open."""
    settings = (
        getattr(request.app.state, "settings", None)
        if request is not None
        else None
    ) or ACSSSettings.from_environment()
    expected = settings.monitoring_api_key or ""
    if not expected and settings.environment not in {"staging", "production"}:
        return
    if not expected:
        raise HTTPException(status_code=503, detail="Monitoring authentication is unavailable")
    supplied_digest = hashlib.sha256((x_acss_monitoring_key or "").encode("utf-8")).digest()
    expected_digest = hashlib.sha256(expected.encode("utf-8")).digest()
    if x_acss_monitoring_key is None or not hmac.compare_digest(
        supplied_digest, expected_digest
    ):
        raise HTTPException(
            status_code=401,
            detail="Monitoring authentication required",
            headers={"WWW-Authenticate": "ApiKey"},
        )


class SyntheticClassifier:
    """Development-only placeholder; its label and confidence are fictitious."""

    metadata = ClassifierMetadata(
        model_name="acss-synthetic-dummy",
        model_version="0.0.0-dummy",
        model_family="SyntheticDummy",
        dataset_provenance="synthetic",
        dataset_version="synthetic-v1",
        artifact_source="development",
        confidence_method="development_constant",
        confidence_calibrated=False,
        development_only=True,
    )

    def predict(self, text: str) -> ClassifierOutput:
        # Consume no text-derived features: this is intentionally only a wiring demo.
        del text
        return ClassifierOutput(label="Incident", confidence=0.5)


def get_classification_service(request: Request) -> ClassificationService:
    """Return the process singleton; an unavailable model never falls back to dummy."""
    service = getattr(request.app.state, "classification_service", None)
    if not isinstance(service, ClassificationService):
        raise HTTPException(status_code=503, detail="Classifier is not ready")
    return service


def get_optional_classification_service(request: Request) -> ClassificationService | None:
    """Return no classifier for partial triage; never manufacture a dummy result."""
    service = getattr(request.app.state, "classification_service", None)
    return service if isinstance(service, ClassificationService) else None


def get_monitoring_runtime(request: Request) -> MonitoringRuntime:
    """Resolve the process monitoring runtime without exposing configuration."""
    runtime = getattr(request.app.state, "monitoring_runtime", None)
    if not isinstance(runtime, MonitoringRuntime):
        raise HTTPException(status_code=503, detail="Monitoring is unavailable")
    return runtime


def get_monitoring_request_context(
    request: Request,
) -> MonitoringRequestContext | None:
    runtime = getattr(request.app.state, "monitoring_runtime", None)
    if not isinstance(runtime, MonitoringRuntime):
        return None
    return MonitoringRequestContext(request)
