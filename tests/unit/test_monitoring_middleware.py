import asyncio
from types import SimpleNamespace

from backend.app.monitoring.middleware import ObservabilityMiddleware
from backend.app.monitoring.runtime import MonitoringRuntime


def test_middleware_records_aggregate_status_without_inspecting_headers_or_body():
    runtime = MonitoringRuntime()
    app = SimpleNamespace(state=SimpleNamespace(monitoring_runtime=runtime))
    captured = []

    async def inner(scope, receive, send):
        # The middleware must not read these values itself.
        await send({"type": "http.response.start", "status": 503})
        await send({"type": "http.response.body", "body": b"private response"})

    middleware = ObservabilityMiddleware(inner)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/ai/classify",
        "headers": [(b"authorization", b"private-token")],
        "app": app,
        "route": SimpleNamespace(path="/api/v1/ai/classify"),
        "state": {},
    }

    async def receive():
        return {"type": "http.request", "body": b"private ticket text"}

    async def send(message):
        captured.append(message)

    asyncio.run(middleware(scope, receive, send))

    assert captured[0]["status"] == 503
    snapshot = runtime.snapshot()
    assert snapshot["total_requests"] == 1
    assert snapshot["failed_requests"] == 1
    assert snapshot["latency_observations"] == 1
    assert snapshot["average_latency_ms"] is not None
    assert snapshot["requests_by_status"] == {"503": 1}
    assert "private-token" not in repr(snapshot)
    assert "private ticket text" not in repr(snapshot)
    assert "private response" not in repr(snapshot)


def test_middleware_counts_client_http_errors_as_failed_requests():
    runtime = MonitoringRuntime()
    app = SimpleNamespace(state=SimpleNamespace(monitoring_runtime=runtime))

    async def bad_request(scope, receive, send):
        await send({"type": "http.response.start", "status": 422})

    middleware = ObservabilityMiddleware(bad_request)
    scope = {
        "type": "http",
        "method": "POST",
        "app": app,
        "route": SimpleNamespace(path="/api/v1/ai/classify"),
        "state": {},
    }

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(message):
        pass

    asyncio.run(middleware(scope, receive, send))
    snapshot = runtime.snapshot()
    assert snapshot["requests_by_status"] == {"422": 1}
    assert snapshot["failed_requests"] == 1
    assert snapshot["errors_by_type"] == {"HTTP_4XX": 1}


def test_middleware_counts_interrupted_request_as_client_disconnect():
    runtime = MonitoringRuntime()
    app = SimpleNamespace(state=SimpleNamespace(monitoring_runtime=runtime))

    async def cancelled(scope, receive, send):
        raise asyncio.CancelledError

    middleware = ObservabilityMiddleware(cancelled)
    scope = {
        "type": "http",
        "method": "GET",
        "app": app,
        "route": SimpleNamespace(path="/health"),
        "state": {},
    }

    async def receive():
        return {"type": "http.disconnect"}

    async def send(message):
        raise AssertionError("cancelled request must not send a response")

    try:
        asyncio.run(middleware(scope, receive, send))
    except asyncio.CancelledError:
        pass
    else:
        raise AssertionError("cancellation must propagate")

    snapshot = runtime.snapshot()
    assert snapshot["total_requests"] == 1
    assert snapshot["failed_requests"] == 1
    assert snapshot["requests_by_status"] == {"499": 1}
    assert snapshot["errors_by_type"] == {"CLIENT_DISCONNECT": 1}
