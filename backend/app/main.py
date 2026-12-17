"""FastAPI application entry point."""

from contextlib import asynccontextmanager
import logging
import time

from fastapi import FastAPI, Request
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from ai_engine.classification.inference import ModelResolutionError

from backend.app.config import ACSSSettings, get_settings
from backend.app.api.v1.ai import router as ai_router
from backend.app.api.v1.monitoring import router as monitoring_router
from backend.app.api.v1.promotion import router as promotion_router
from backend.app.api.v1.tickets import router as tickets_router
from backend.app.api.v1.knowledge import router as knowledge_router
from backend.app.api.v1.rag import router as rag_router
from backend.app.api.v1.incidents import router as incidents_router
from backend.app.api.v1.mlflow_showcase import router as mlflow_showcase_router
from backend.app.api.dependencies import validate_monitoring_auth_configuration
from backend.app.monitoring.middleware import ObservabilityMiddleware
from backend.app.monitoring.runtime import MonitoringRuntime
from backend.app.services.inference_lifecycle import ManagedClassificationService
from backend.app.services.model_lifecycle import build_classification_service_from_environment
from backend.app.services.rag_service import RagService


logger = logging.getLogger(__name__)


def liveness() -> dict[str, str]:
    """Process liveness, independent of model readiness."""
    return {"status": "live"}


def readiness(request: Request = None) -> dict[str, str]:  # type: ignore[assignment]
    """Readiness for an app request, with legacy direct-call compatibility."""
    application = request.app if request is not None else app
    if not getattr(application.state, "classification_ready", False):
        from fastapi import HTTPException

        raise HTTPException(status_code=503, detail="Classifier is not ready")
    return {"status": "ready"}


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load one explicitly selected classifier per process; never use a fallback."""
    application.state.classification_service = None
    application.state.model_lifecycle = None
    application.state.classification_ready = False
    settings = get_settings()
    application.state.settings = settings
    if getattr(application.state, "rag_service", None) is None:
        application.state.rag_service = RagService()
    validate_monitoring_auth_configuration(settings)
    monitoring = MonitoringRuntime(settings=settings)
    application.state.monitoring_runtime = monitoring
    monitoring.start()
    try:
        load_started = time.perf_counter()
        try:
            manager = ManagedClassificationService(
                lambda: build_classification_service_from_environment(settings)
            )
            application.state.model_lifecycle = manager
            snapshot = manager.initialize()
            application.state.classification_service = snapshot.service
            application.state.classification_ready = True
            metadata = snapshot.service.metadata
            load_duration = (time.perf_counter() - load_started) * 1000.0
            monitoring.record_model_load(metadata, duration_ms=load_duration, success=True)
            logger.info(
                "classification serving ready",
                extra={
                    "model_name": metadata.model_name,
                    "model_version": metadata.model_version,
                    "model_family": metadata.model_family,
                    "dataset_provenance": metadata.dataset_provenance,
                    "development_only": metadata.development_only,
                },
            )
        except Exception as exc:
            load_duration = (time.perf_counter() - load_started) * 1000.0
            monitoring.record_model_load(
                None,
                duration_ms=load_duration,
                success=False,
                error_type=(
                    "MODEL_RESOLUTION_ERROR"
                    if isinstance(exc, ModelResolutionError)
                    else "MODEL_LOAD_ERROR"
                ),
            )
            logger.error(
                "classification serving startup failed",
                extra={"error_type": type(exc).__name__},
            )
            if settings.classifier_mode == "mlflow":
                # Fail process startup in explicit Registry-serving mode. Do not
                # leak client errors, paths, URIs, or credentials in the exception.
                raise RuntimeError("Configured MLflow classifier could not be loaded") from None
            # Keep liveness available while readiness reports a generic failure.
            application.state.classification_service = None
        yield
    finally:
        application.state.classification_service = None
        application.state.model_lifecycle = None
        application.state.classification_ready = False
        monitoring.stop()
        rag_service = getattr(application.state, "rag_service", None)
        if rag_service is not None:
            rag_service.close()
        application.state.monitoring_runtime = None
        application.state.settings = None
        application.state.rag_service = None
        logger.info("classification serving stopped")


def create_app(settings: ACSSSettings | None = None) -> FastAPI:
    """Build the same application with explicit, testable CORS configuration."""
    cors_origins = (
        settings.cors_allowed_origins
        if settings is not None
        else ACSSSettings.cors_origins_from_environment()
    )
    application = FastAPI(title="ACSS API", lifespan=lifespan)
    application.add_middleware(ObservabilityMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-ACSS-Monitoring-Key"],
    )
    application.include_router(ai_router, prefix="/api/v1/ai", tags=["AI"])
    application.include_router(
        monitoring_router, prefix="/api/v1/monitoring", tags=["Monitoring"]
    )
    application.include_router(
        promotion_router, prefix="/api/v1/promotion", tags=["Promotion"]
    )
    application.include_router(tickets_router, prefix="/api/v1/tickets", tags=["Tickets"])
    application.include_router(knowledge_router, prefix="/api/v1", tags=["Knowledge"])
    application.include_router(rag_router, prefix="/api/v1", tags=["RAG"])
    application.include_router(incidents_router, prefix="/api/v1/incidents", tags=["Incidents"])
    application.include_router(
        mlflow_showcase_router, prefix="/api/v1/mlflow", tags=["MLflow showcase"]
    )

    @application.exception_handler(RequestValidationError)
    async def sanitized_request_validation_error(
        request: Request, exc: RequestValidationError
    ):
        """Avoid echoing rejected ticket text from Pydantic's validation details."""
        if request.url.path == "/api/v1/ai/classify":
            return JSONResponse(
                status_code=422,
                content={"detail": "Invalid classification request"},
            )
        return await request_validation_exception_handler(request, exc)

    application.add_api_route("/health", liveness, methods=["GET"], tags=["Health"])
    application.add_api_route("/health/live", liveness, methods=["GET"], tags=["Health"])
    application.add_api_route("/ready", readiness, methods=["GET"], tags=["Health"])
    application.add_api_route(
        "/health/ready", readiness, methods=["GET"], tags=["Health"]
    )

    return application


app = create_app()
