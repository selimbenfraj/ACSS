"""SQLite persistence for minute-level aggregates only; never stores requests."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import sqlite3
from typing import Any, Iterator, Protocol


REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MONITORING_DB = REPOSITORY_ROOT / ".monitoring" / "acss-monitoring.sqlite3"
MLFLOW_DB = (REPOSITORY_ROOT / ".mlflow" / "mlflow.db").resolve()


class MonitoringStore(Protocol):
    def initialize(self) -> None: ...
    def write_batch(self, events: list[dict[str, Any]]) -> None: ...
    def request_aggregates(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]: ...
    def model_aggregates(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]: ...
    def prediction_aggregates(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]: ...
    def prediction_timeline(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]: ...
    def error_aggregates(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]: ...
    def prune_expired(self, *, retention_days: int, batch_size: int) -> int: ...


class UnavailableMonitoringStore:
    """Fail-open placeholder used when monitoring configuration is invalid."""

    def initialize(self) -> None:
        raise OSError("Monitoring storage is unavailable")

    def write_batch(self, events: list[dict[str, Any]]) -> None:
        raise OSError("Monitoring storage is unavailable")

    def __getattr__(self, name: str):
        if name.endswith("aggregates") or name == "prediction_timeline":
            return lambda **kwargs: []
        raise AttributeError(name)

    def prune_expired(self, *, retention_days: int, batch_size: int) -> int:
        raise OSError("Monitoring storage is unavailable")


class SQLiteMonitoringStore:
    """Dedicated SQLite file with bounded labels and minute aggregate rows."""

    def __init__(
        self,
        path: str | Path = DEFAULT_MONITORING_DB,
        *,
        busy_timeout_ms: int | None = None,
        retention_days: int | None = None,
        retention_batch_size: int | None = None,
    ) -> None:
        self.path = Path(path).expanduser().resolve()
        if self.path == MLFLOW_DB or self.path.name.casefold() == "mlflow.db":
            raise ValueError("Monitoring storage must never use the MLflow database")
        self.busy_timeout_ms = busy_timeout_ms if busy_timeout_ms is not None else int(
            os.getenv("ACSS_MONITORING_BUSY_TIMEOUT_MS", "5000")
        )
        self.retention_days = retention_days if retention_days is not None else int(
            os.getenv("ACSS_MONITORING_RETENTION_DAYS", "0")
        )
        self.retention_batch_size = retention_batch_size if retention_batch_size is not None else int(
            os.getenv("ACSS_MONITORING_RETENTION_BATCH_SIZE", "1000")
        )
        if not 1 <= self.busy_timeout_ms <= 30_000:
            raise ValueError("ACSS_MONITORING_BUSY_TIMEOUT_MS must be between 1 and 30000")
        if not 0 <= self.retention_days <= 36_500:
            raise ValueError("ACSS_MONITORING_RETENTION_DAYS must be between 0 and 36500")
        if not 1 <= self.retention_batch_size <= 10_000:
            raise ValueError("ACSS_MONITORING_RETENTION_BATCH_SIZE must be between 1 and 10000")

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path, timeout=self.busy_timeout_ms / 1000.0)
        connection.row_factory = sqlite3.Row
        connection.execute(f"PRAGMA busy_timeout = {self.busy_timeout_ms}")
        connection.execute("PRAGMA synchronous = NORMAL")
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS monitoring_minute_aggregates (
                    bucket_minute TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    method TEXT NOT NULL,
                    status_code INTEGER NOT NULL,
                    model_name TEXT NOT NULL,
                    model_version TEXT NOT NULL,
                    predicted_label TEXT NOT NULL,
                    error_type TEXT NOT NULL,
                    request_count INTEGER NOT NULL DEFAULT 0,
                    successful_requests INTEGER NOT NULL DEFAULT 0,
                    failed_requests INTEGER NOT NULL DEFAULT 0,
                    request_latency_sum_ms REAL NOT NULL DEFAULT 0,
                    prediction_count INTEGER NOT NULL DEFAULT 0,
                    prediction_errors INTEGER NOT NULL DEFAULT 0,
                    prediction_latency_sum_ms REAL NOT NULL DEFAULT 0,
                    model_load_count INTEGER NOT NULL DEFAULT 0,
                    model_load_failures INTEGER NOT NULL DEFAULT 0,
                    model_load_latency_sum_ms REAL NOT NULL DEFAULT 0,
                    PRIMARY KEY (
                        bucket_minute, event_type, endpoint, method, status_code,
                        model_name, model_version, predicted_label, error_type
                    )
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_monitoring_bucket_event "
                "ON monitoring_minute_aggregates(bucket_minute, event_type)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_monitoring_errors "
                "ON monitoring_minute_aggregates(bucket_minute, error_type)"
            )

    @staticmethod
    def _minute(timestamp: str) -> str:
        parsed = datetime.fromisoformat(timestamp)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        minute = parsed.astimezone(timezone.utc).replace(second=0, microsecond=0)
        return minute.isoformat()

    def write_batch(self, events: list[dict[str, Any]]) -> None:
        if not events:
            return
        sql = """
            INSERT INTO monitoring_minute_aggregates (
                bucket_minute,event_type,endpoint,method,status_code,model_name,
                model_version,predicted_label,error_type,request_count,
                successful_requests,failed_requests,request_latency_sum_ms,
                prediction_count,prediction_errors,prediction_latency_sum_ms,
                model_load_count,model_load_failures,model_load_latency_sum_ms
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT (bucket_minute,event_type,endpoint,method,status_code,
                model_name,model_version,predicted_label,error_type)
            DO UPDATE SET
                request_count=request_count+excluded.request_count,
                successful_requests=successful_requests+excluded.successful_requests,
                failed_requests=failed_requests+excluded.failed_requests,
                request_latency_sum_ms=request_latency_sum_ms+excluded.request_latency_sum_ms,
                prediction_count=prediction_count+excluded.prediction_count,
                prediction_errors=prediction_errors+excluded.prediction_errors,
                prediction_latency_sum_ms=prediction_latency_sum_ms+excluded.prediction_latency_sum_ms,
                model_load_count=model_load_count+excluded.model_load_count,
                model_load_failures=model_load_failures+excluded.model_load_failures,
                model_load_latency_sum_ms=model_load_latency_sum_ms+excluded.model_load_latency_sum_ms
        """
        rows = [
            (
                self._minute(event["timestamp"]),
                event["event_type"],
                event["endpoint"],
                event["method"],
                event["status_code"],
                event["model_name"],
                event["model_version"],
                event["predicted_label"],
                event["error_type"],
                event["request_count"],
                event["successful_requests"],
                event["failed_requests"],
                event["request_latency_sum_ms"],
                event["prediction_count"],
                event["prediction_errors"],
                event["prediction_latency_sum_ms"],
                event["model_load_count"],
                event["model_load_failures"],
                event["model_load_latency_sum_ms"],
            )
            for event in events
        ]
        with self._connection() as connection:
            connection.executemany(sql, rows)

    def _since(self, since_minutes: int) -> str:
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=since_minutes)
        return cutoff.replace(second=0, microsecond=0).isoformat()

    @staticmethod
    def _dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
        return [dict(row) for row in rows]

    def request_aggregates(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT endpoint,method,status_code,MAX(bucket_minute) AS latest_bucket,
                    SUM(request_count) AS total_requests,
                    SUM(successful_requests) AS successful_requests,
                    SUM(failed_requests) AS failed_requests,
                    SUM(request_latency_sum_ms) AS total_latency_ms,
                    SUM(request_count) AS latency_observations
                FROM monitoring_minute_aggregates
                WHERE event_type='request' AND bucket_minute>=?
                GROUP BY endpoint,method,status_code
                ORDER BY latest_bucket DESC LIMIT ?
                """,
                (self._since(since_minutes), limit),
            ).fetchall()
        return self._dicts(rows)

    def model_aggregates(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT model_name,model_version,MAX(bucket_minute) AS latest_bucket,
                    SUM(prediction_count) AS prediction_count,
                    SUM(prediction_errors) AS prediction_errors,
                    SUM(prediction_latency_sum_ms) AS prediction_latency_sum_ms,
                    SUM(model_load_count) AS model_load_count,
                    SUM(model_load_failures) AS model_load_failures,
                    SUM(model_load_latency_sum_ms) AS model_load_latency_sum_ms
                FROM monitoring_minute_aggregates
                WHERE bucket_minute>=? AND model_name<>''
                GROUP BY model_name,model_version
                ORDER BY latest_bucket DESC LIMIT ?
                """,
                (self._since(since_minutes), limit),
            ).fetchall()
        return self._dicts(rows)

    def prediction_aggregates(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT model_name,model_version,predicted_label,
                    SUM(prediction_count) AS prediction_count,
                    MAX(bucket_minute) AS latest_bucket
                FROM monitoring_minute_aggregates
                WHERE event_type='request' AND bucket_minute>=? AND predicted_label<>''
                GROUP BY model_name,model_version,predicted_label
                ORDER BY latest_bucket DESC LIMIT ?
                """,
                (self._since(since_minutes), limit),
            ).fetchall()
        return self._dicts(rows)

    def prediction_timeline(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT bucket_minute,model_name,model_version,
                    SUM(prediction_count) AS prediction_count
                FROM monitoring_minute_aggregates
                WHERE event_type='request' AND bucket_minute>=? AND model_name<>''
                GROUP BY bucket_minute,model_name,model_version
                ORDER BY bucket_minute DESC LIMIT ?
                """,
                (self._since(since_minutes), limit),
            ).fetchall()
        return self._dicts(rows)

    def error_aggregates(self, *, since_minutes: int, limit: int) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT endpoint,error_type,status_code,MAX(bucket_minute) AS latest_bucket,
                    SUM(CASE WHEN event_type='request' THEN failed_requests
                        ELSE prediction_errors+model_load_failures END) AS error_count
                FROM monitoring_minute_aggregates
                WHERE bucket_minute>=? AND error_type<>''
                GROUP BY endpoint,error_type,status_code
                ORDER BY latest_bucket DESC LIMIT ?
                """,
                (self._since(since_minutes), limit),
            ).fetchall()
        return self._dicts(rows)

    def prune_expired(
        self,
        *,
        retention_days: int | None = None,
        batch_size: int | None = None,
    ) -> int:
        """Delete one bounded batch of old monitoring aggregates only.

        A retention period of zero disables deletion. This method is explicit
        and is never called by request handling or the persistence worker.
        """
        days = self.retention_days if retention_days is None else retention_days
        size = self.retention_batch_size if batch_size is None else batch_size
        if isinstance(days, bool) or not isinstance(days, int) or days < 0:
            raise ValueError("retention_days must be a non-negative integer")
        if isinstance(size, bool) or not isinstance(size, int) or not 1 <= size <= 10_000:
            raise ValueError("batch_size must be between 1 and 10000")
        if days == 0:
            return 0
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).replace(
            second=0, microsecond=0
        ).isoformat()
        with self._connection() as connection:
            cursor = connection.execute(
                "DELETE FROM monitoring_minute_aggregates WHERE rowid IN ("
                "SELECT rowid FROM monitoring_minute_aggregates "
                "WHERE bucket_minute < ? ORDER BY bucket_minute LIMIT ?)",
                (cutoff, size),
            )
            return max(cursor.rowcount, 0)
