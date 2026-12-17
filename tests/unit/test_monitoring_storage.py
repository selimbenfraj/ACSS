from datetime import datetime, timedelta, timezone
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from backend.app.monitoring.runtime import MonitoringRuntime
from backend.app.monitoring.storage import SQLiteMonitoringStore


def _event(*, timestamp=None, label="Incident", status=200):
    return {
        "event_type": "request",
        "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
        "endpoint": "/api/v1/ai/classify",
        "method": "POST",
        "status_code": status,
        "model_name": "fixture-model",
        "model_version": "4",
        "predicted_label": label,
        "error_type": "" if status < 400 else "HTTP_5XX",
        "request_count": 1,
        "successful_requests": int(status < 400),
        "failed_requests": int(status >= 400),
        "request_latency_sum_ms": 15.0,
        "prediction_count": int(bool(label) and status < 400),
        "prediction_errors": 0,
        "prediction_latency_sum_ms": 10.0,
        "model_load_count": 0,
        "model_load_failures": 0,
        "model_load_latency_sum_ms": 0.0,
    }


def test_sqlite_store_upserts_only_aggregates_and_supports_queries(tmp_path):
    database = tmp_path / "private-monitoring.sqlite3"
    store = SQLiteMonitoringStore(database)
    store.initialize()
    store.write_batch([_event(), _event(label="Request"), _event(status=503, label="")])

    requests = store.request_aggregates(since_minutes=60, limit=100)
    assert sum(item["total_requests"] for item in requests) == 3
    assert all("ticket" not in repr(item).casefold() for item in requests)
    models = store.model_aggregates(since_minutes=60, limit=100)
    assert models[0]["model_name"] == "fixture-model"
    assert models[0]["prediction_count"] == 2
    predictions = store.prediction_aggregates(since_minutes=60, limit=100)
    assert {item["predicted_label"] for item in predictions} == {"Incident", "Request"}
    errors = store.error_aggregates(since_minutes=60, limit=100)
    assert errors[0]["error_count"] == 1

    with sqlite3.connect(store.path) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(monitoring_minute_aggregates)")}
        assert not columns.intersection({"body", "request_text", "headers", "response_body", "ticket_id"})


def test_storage_filters_old_buckets_and_limits_results(tmp_path):
    store = SQLiteMonitoringStore(tmp_path / "monitoring.sqlite3")
    store.initialize()
    old = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    store.write_batch([_event(timestamp=old), _event(), _event(label="Request")])
    assert sum(item["total_requests"] for item in store.request_aggregates(since_minutes=60, limit=10)) == 2
    assert len(store.prediction_timeline(since_minutes=60, limit=1)) == 1


def test_monitoring_store_refuses_mlflow_database_path(tmp_path):
    with pytest.raises(ValueError, match="must never use the MLflow database"):
        SQLiteMonitoringStore(tmp_path / "mlflow.db")


def test_runtime_persists_aggregates_but_process_counters_reset(tmp_path):
    database = tmp_path / "monitoring.sqlite3"
    runtime = MonitoringRuntime(store=SQLiteMonitoringStore(database))
    runtime.start()
    runtime.record_request(
        method="GET", endpoint="/health", status_code=200, duration_ms=2.5
    )
    assert runtime.flush(timeout_seconds=3)
    assert runtime.snapshot()["total_requests"] == 1
    runtime.stop()

    restarted = MonitoringRuntime(store=SQLiteMonitoringStore(database))
    restarted.start()
    assert restarted.flush(timeout_seconds=3)
    assert restarted.snapshot()["total_requests"] == 0
    rows = restarted.request_aggregates(since_minutes=60, limit=10)
    assert sum(item["total_requests"] for item in rows) == 1
    restarted.stop()


class BrokenStore:
    def initialize(self):
        raise OSError("private path detail")

    def write_batch(self, events):
        raise OSError("private path detail")


def test_storage_failures_degrade_monitoring_without_failing_collection():
    runtime = MonitoringRuntime(store=BrokenStore())
    runtime.start()
    runtime.record_request(
        method="GET", endpoint="/health", status_code=200, duration_ms=1
    )
    assert runtime.flush(timeout_seconds=3)
    snapshot = runtime.snapshot()
    assert snapshot["total_requests"] == 1
    assert snapshot["storage_available"] is False
    assert snapshot["storage_status"] == "degraded"
    assert snapshot["storage_errors"] >= 1
    assert "private path detail" not in repr(snapshot)
    runtime.stop()


def test_retention_is_disabled_by_default_and_deletes_only_bounded_old_batches(tmp_path):
    store = SQLiteMonitoringStore(tmp_path / "monitoring.sqlite3", retention_days=0)
    store.initialize()
    old = (datetime.now(timezone.utc) - timedelta(days=10)).isoformat()
    recent = datetime.now(timezone.utc).isoformat()
    store.write_batch(
        [
            _event(timestamp=old, status=status, label="" if status >= 400 else "Incident")
            for status in (200, 201, 202, 203)
        ]
        + [_event(timestamp=recent)]
    )
    assert store.prune_expired(batch_size=2) == 0

    with sqlite3.connect(store.path) as connection:
        connection.execute("CREATE TABLE unrelated_data (value TEXT)")
        connection.execute("INSERT INTO unrelated_data VALUES ('preserve')")

    assert store.prune_expired(retention_days=7, batch_size=2) == 2
    assert store.prune_expired(retention_days=7, batch_size=2) == 2
    assert store.prune_expired(retention_days=7, batch_size=2) == 0
    rows = store.request_aggregates(since_minutes=60, limit=10)
    assert sum(item["total_requests"] for item in rows) == 1
    with sqlite3.connect(store.path) as connection:
        assert connection.execute("SELECT value FROM unrelated_data").fetchone() == ("preserve",)


def test_multiple_runtime_instances_share_sqlite_aggregates_concurrently(tmp_path):
    database = tmp_path / "shared-monitoring.sqlite3"
    stores = [SQLiteMonitoringStore(database), SQLiteMonitoringStore(database)]
    for store in stores:
        store.initialize()
    runtimes = [MonitoringRuntime(store=store) for store in stores]
    for runtime in runtimes:
        runtime.start()

    def send_batch(runtime, count):
        for _ in range(count):
            runtime.record_request(
                method="GET", endpoint="/health", status_code=200, duration_ms=1.0
            )

    read_failures = []

    def read_while_writing():
        for _ in range(30):
            try:
                stores[0].request_aggregates(since_minutes=60, limit=10)
            except sqlite3.OperationalError as exc:
                read_failures.append(type(exc).__name__)

    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(send_batch, runtime, 50) for runtime in runtimes]
        reader = pool.submit(read_while_writing)
        for job in jobs:
            job.result(timeout=10)
        reader.result(timeout=10)
    assert all(runtime.flush(timeout_seconds=10) for runtime in runtimes)
    totals = stores[0].request_aggregates(since_minutes=60, limit=10)
    assert sum(item["total_requests"] for item in totals) == 100
    assert [runtime.snapshot()["total_requests"] for runtime in runtimes] == [50, 50]
    assert not read_failures
    assert all(runtime.stop(timeout_seconds=5) for runtime in runtimes)


def test_shutdown_drains_queued_rows_and_closes_sqlite_connections(tmp_path):
    database = tmp_path / "shutdown-monitoring.sqlite3"
    store = SQLiteMonitoringStore(database)
    runtime = MonitoringRuntime(store=store)
    runtime.start()
    for _ in range(10):
        runtime.record_request(
            method="POST", endpoint="/api/v1/ai/classify", status_code=200,
            duration_ms=2.0, predicted_label="Request", model_name="test", model_version="1",
        )
    assert runtime.stop(timeout_seconds=5)
    assert sum(
        row["total_requests"] for row in store.request_aggregates(since_minutes=60, limit=20)
    ) == 10
    assert store.prune_expired(retention_days=1, batch_size=1) == 0


def test_write_batch_rolls_back_partial_transaction_and_store_recovers(tmp_path):
    database = tmp_path / "atomic-batch.sqlite3"
    store = SQLiteMonitoringStore(database)
    store.initialize()
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TRIGGER reject_endpoint BEFORE INSERT ON monitoring_minute_aggregates "
            "WHEN NEW.endpoint = '/reject' BEGIN SELECT RAISE(ABORT, 'synthetic abort'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        store.write_batch([_event(), _event() | {"endpoint": "/reject"}])
    assert store.request_aggregates(since_minutes=60, limit=10) == []

    store.write_batch([_event()])
    assert sum(
        row["total_requests"] for row in store.request_aggregates(since_minutes=60, limit=10)
    ) == 1
