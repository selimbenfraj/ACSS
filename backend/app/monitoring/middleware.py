"""ASGI request instrumentation with aggregate-only dimensions."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from backend.app.monitoring.metrics import ALLOWED_ERROR_TYPES
from backend.app.monitoring.runtime import MonitoringRuntime


logger = logging.getLogger(__name__)


class ObservabilityMiddleware:
    """Measure HTTP status and duration without reading request/response bodies."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        started = time.perf_counter()
        status_code: int | None = None

        async def observed_send(message: dict[str, Any]) -> None:
            nonlocal status_code
            if message.get("type") == "http.response.start":
                status_code = int(message.get("status", 500))
            await send(message)

        try:
            await self.app(scope, receive, observed_send)
        except asyncio.CancelledError:
            status_code = status_code or 499
            raise
        except Exception:
            status_code = status_code or 500
            raise
        finally:
            elapsed_ms = max((time.perf_counter() - started) * 1000.0, 0.0)
            app = scope.get("app")
            runtime = getattr(getattr(app, "state", None), "monitoring_runtime", None)
            if isinstance(runtime, MonitoringRuntime):
                route = scope.get("route")
                endpoint = getattr(route, "path", None)
                if not isinstance(endpoint, str) or not endpoint.startswith("/"):
                    endpoint = "/unmatched"
                state = scope.get("state")
                annotation = state.get("acss_monitoring", {}) if isinstance(state, dict) else {}
                final_status = status_code if status_code is not None else 499
                error_type = annotation.get("error_type")
                if error_type not in ALLOWED_ERROR_TYPES:
                    error_type = (
                        "CLIENT_DISCONNECT" if final_status == 499 else
                        "HTTP_4XX" if 400 <= final_status < 500 else
                        "HTTP_5XX" if final_status >= 500 else
                        None
                    )
                try:
                    runtime.record_request(
                        method=scope.get("method", "OTHER"),
                        endpoint=endpoint,
                        status_code=final_status,
                        duration_ms=elapsed_ms,
                        model_name=annotation.get("model_name"),
                        model_version=annotation.get("model_version"),
                        predicted_label=annotation.get("predicted_label"),
                        prediction_latency_ms=annotation.get("prediction_latency_ms"),
                        error_type=error_type,
                    )
                except Exception as exc:
                    # Observability is best-effort and must not fail serving.
                    logger.warning(
                        "request metric collection failed",
                        extra={"error_type": type(exc).__name__},
                    )
