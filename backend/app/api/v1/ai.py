"""Classification inference endpoint."""

import logging
import time

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.app.monitoring.runtime import MonitoringRequestContext
from backend.app.api.dependencies import (
    get_classification_service,
    get_monitoring_request_context,
    get_monitoring_runtime,
)
from backend.app.monitoring.runtime import MonitoringRuntime
from backend.app.schemas.ai import (
    ClassificationErrorResponse,
    ClassificationRequest,
    ClassificationResponse,
)
from backend.app.services.classification_service import (
    ClassificationInputError,
    ClassificationService,
    ClassifierExecutionError,
    InvalidClassifierOutput,
)

router = APIRouter()
logger = logging.getLogger(__name__)

# Derived from MAX_TEXT_CHARS (10,000 characters, up to 4 UTF-8 bytes each).
MAX_REQUEST_BYTES = 64 * 1024


def enforce_payload_limit(request: Request) -> None:
    """Reject oversized bodies before they are parsed into a model."""
    header = request.headers.get("content-length")
    if header is None:
        return
    try:
        declared = int(header)
    except ValueError:
        raise HTTPException(status_code=413, detail="Request payload is too large") from None
    if declared < 0 or declared > MAX_REQUEST_BYTES:
        raise HTTPException(status_code=413, detail="Request payload is too large")


@router.post(
    "/classify",
    response_model=ClassificationResponse,
    dependencies=[Depends(enforce_payload_limit)],
    responses={
        413: {"model": ClassificationErrorResponse, "description": "Payload too large"},
        422: {"model": ClassificationErrorResponse, "description": "Invalid request"},
        502: {"model": ClassificationErrorResponse, "description": "Invalid classifier output"},
        503: {"model": ClassificationErrorResponse, "description": "Classifier unavailable"},
    },
)
def classify(
    request: ClassificationRequest,
    service: ClassificationService = Depends(get_classification_service),
    monitoring: MonitoringRequestContext | None = Depends(get_monitoring_request_context),
    runtime: MonitoringRuntime | None = Depends(get_monitoring_runtime),
) -> ClassificationResponse:
    started = time.perf_counter()
    try:
        result = service.classify(request.text)
    except ClassificationInputError as exc:
        if isinstance(monitoring, MonitoringRequestContext):
            monitoring.record_validation_error()
        logger.warning("classification request rejected", extra={"error_type": type(exc).__name__})
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except ClassifierExecutionError:
        if isinstance(monitoring, MonitoringRequestContext):
            monitoring.record_prediction_error(
                model_name=service.metadata.model_name,
                model_version=service.metadata.model_version,
                error_type="PREDICTION_EXECUTION_ERROR",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
        logger.error("classification inference failed", extra={"error_type": "ClassifierExecutionError"})
        raise HTTPException(status_code=503, detail="Classifier is unavailable") from None
    except InvalidClassifierOutput:
        if isinstance(monitoring, MonitoringRequestContext):
            monitoring.record_prediction_error(
                model_name=service.metadata.model_name,
                model_version=service.metadata.model_version,
                error_type="PREDICTION_OUTPUT_ERROR",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
        logger.error("classifier response failed validation", extra={"error_type": "InvalidClassifierOutput"})
        raise HTTPException(status_code=502, detail="Classifier returned an invalid response") from None
    if isinstance(monitoring, MonitoringRequestContext):
        monitoring.record_prediction(
            model_name=result.model_name,
            model_version=result.model_version,
            label=result.label,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
    if isinstance(runtime, MonitoringRuntime):
        runtime.record_confidence(result.confidence)
    logger.info(
        "classification completed",
        extra={
            "model_name": result.model_name,
            "model_version": result.model_version,
            "model_family": result.model_metadata.model_family,
            "confidence": result.confidence,
        },
    )
    return ClassificationResponse(
        label=result.label,
        confidence=result.confidence,
        model_name=result.model_name,
        model_version=result.model_version,
    )
