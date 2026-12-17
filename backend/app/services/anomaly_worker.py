"""Bounded periodic worker for the application-owned ticket event stream."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import os
import tempfile
import time
from typing import TextIO

from sqlalchemy import select
from sqlalchemy.orm import Session

from ai_engine.anomaly_detection.detector import IsolationForestRuntimeProvider
from ai_engine.anomaly_detection.event_processor import (
    MAX_WINDOW_BACKFILL,
    WINDOW_MINUTES,
    _as_utc,
    _aligned_window_start,
    process_pending_events,
    record_collection_coverage,
)
from backend.app.database.session import TicketDatabase, ticket_database_url
from backend.app.models.anomaly import AnomalyMonitorScope, AnomalyWorkerHeartbeat, utc_now

WORKER_ID = "acss-anomaly-worker-v1"
MAX_CONSECUTIVE_FAILURES = 3


def _update_heartbeat(session: Session, *, status: str, result: dict | None = None,
                      diagnostic_code: str | None = None) -> None:
    """Persist aggregate worker health; never persist exception text or event data."""
    now = utc_now()
    row = session.get(AnomalyWorkerHeartbeat, WORKER_ID)
    if row is None:
        row = AnomalyWorkerHeartbeat(worker_id=WORKER_ID, status=status, updated_at=now)
        session.add(row)
    row.status = status
    row.updated_at = now
    row.diagnostic_code = diagnostic_code
    if result is not None:
        row.last_successful_cycle_at = now
        row.processing_lag_seconds = float(result.get("processing_lag_seconds", 0.0))
        row.cycle_duration_ms = float(result.get("processing_duration_ms", 0.0))
        row.processed_events = int(result.get("processed", 0))
        row.consecutive_failures = 0
        row.isolation_forest_state = str(result.get("isolation_forest_state", "UNAVAILABLE"))[:24]
    else:
        row.consecutive_failures = int(row.consecutive_failures or 0) + 1


def _record_cycle_failure(database: TicketDatabase) -> None:
    """Commit only a safe failure heartbeat after the failed work transaction rolls back."""
    session = database.session()
    try:
        _update_heartbeat(session, status="FAILED", diagnostic_code="CYCLE_FAILED")
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


class WorkerAlreadyRunning(RuntimeError):
    """A second worker for the same configured database was started."""


class SingleWorkerLock:
    """Cross-platform, non-blocking per-database process lock."""

    def __init__(self, database_url: str) -> None:
        key = hashlib.sha256(database_url.encode("utf-8")).hexdigest()[:20]
        self.path = os.path.join(tempfile.gettempdir(), f"acss-anomaly-worker-{key}.lock")
        self._file: TextIO | None = None

    def acquire(self) -> None:
        self._file = open(self.path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt
                self._file.seek(0)
                if not self._file.read(1):
                    self._file.write(b"0")
                    self._file.flush()
                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._file.close()
            self._file = None
            raise WorkerAlreadyRunning("anomaly worker already owns this database") from None

    def release(self) -> None:
        if self._file is None:
            return
        try:
            if os.name == "nt":
                import msvcrt
                self._file.seek(0)
                msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self._file.fileno(), fcntl.LOCK_UN)
        finally:
            self._file.close()
            self._file = None


def run_cycle(database: TicketDatabase, *, now: datetime | None = None, batch_size: int = 200,
              window_minutes: int = WINDOW_MINUTES,
              isolation_forest_provider: IsolationForestRuntimeProvider | None = None) -> dict[str, int | float | str]:
    """Declare bounded coverage for registered scopes and process one event batch.

    Coverage means the app-owned event table was successfully queried after the
    configured lateness window. It does not claim an external source was polled.
    """
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None or current.utcoffset() is None:
        raise ValueError("worker time must be timezone-aware")
    current = current.astimezone(timezone.utc)
    if not 1 <= window_minutes <= 1440:
        raise ValueError("window_minutes must be between 1 and 1440")
    started = time.perf_counter()
    provider = isolation_forest_provider or IsolationForestRuntimeProvider(None, "UNAVAILABLE", "NOT_CONFIGURED")
    session = database.session()
    try:
        scopes = list(session.scalars(select(AnomalyMonitorScope).where(AnomalyMonitorScope.stopped_at.is_(None)).order_by(AnomalyMonitorScope.lane, AnomalyMonitorScope.service_key)))
        eligible_end = current - timedelta(minutes=5 + window_minutes)  # window width plus late-event allowance
        materialized = 0
        remaining = MAX_WINDOW_BACKFILL
        for scope in scopes:
            if remaining <= 0:
                break
            first = _aligned_window_start(scope.active_from, window_minutes)
            if first < _as_utc(scope.active_from):
                first += timedelta(minutes=window_minutes)
            last = _aligned_window_start(eligible_end, window_minutes)
            if first > last:
                continue
            span = int((last - first).total_seconds() // (window_minutes * 60)) + 1
            begin = max(first, last - timedelta(minutes=window_minutes * (min(span, remaining) - 1)))
            cursor = begin
            while cursor <= last and remaining > 0:
                record_collection_coverage(session, lane=scope.lane, service_key=scope.service_key,
                    window_start=cursor, window_minutes=window_minutes, complete=True)
                cursor += timedelta(minutes=window_minutes)
                remaining -= 1
                materialized += 1
        session.flush()
        counts = process_pending_events(
            session, now=current, batch_size=batch_size,
            window_minutes=window_minutes,
            isolation_forest=provider.detector,
            isolation_forest_state=provider.state,
            commit=False,
        )
        result = {**counts, "coverage_intervals_checked": materialized,
                "isolation_forest_state": provider.state,
                "processing_duration_ms": (time.perf_counter() - started) * 1000.0,
                "processing_lag_seconds": max(0.0, (current - eligible_end).total_seconds())}
        _update_heartbeat(session, status="AVAILABLE", result=result)
        session.commit()
        return result
    except Exception:
        session.rollback()
        try:
            _record_cycle_failure(database)
        except Exception:
            # A heartbeat write must never mask the original processing failure.
            pass
        raise
    finally:
        session.close()


def run_worker(*, interval_seconds: float = 15.0, batch_size: int = 200,
               window_minutes: int | None = None, database: TicketDatabase | None = None,
               stop_event=None, once: bool = False) -> None:
    """Run only when explicitly invoked; scheduling is never started in FastAPI."""
    if not 5 <= interval_seconds <= 3600:
        raise ValueError("worker interval must be between 5 and 3600 seconds")
    if not 1 <= batch_size <= 500:
        raise ValueError("worker batch size must be between 1 and 500")
    duration = window_minutes if window_minutes is not None else int(os.environ.get("ACSS_ANOMALY_WINDOW_MINUTES", str(WINDOW_MINUTES)))
    if not 1 <= duration <= 1440:
        raise ValueError("ACSS_ANOMALY_WINDOW_MINUTES must be between 1 and 1440")
    if not once and os.environ.get("ACSS_ANOMALY_WORKER_ENABLED", "false").casefold() != "true":
        raise RuntimeError("set ACSS_ANOMALY_WORKER_ENABLED=true to run the development worker")
    url = ticket_database_url()
    owned_database = database is None
    database = database or TicketDatabase(url)
    lock = SingleWorkerLock(url)
    lock.acquire()
    failures = 0
    try:
        provider = IsolationForestRuntimeProvider.from_environment()
        while True:
            try:
                result = run_cycle(database, batch_size=batch_size, window_minutes=duration,
                                   isolation_forest_provider=provider)
                failures = 0
                # Aggregate-only diagnostics: no ticket IDs, texts or secrets.
                print({key: value for key, value in result.items() if key not in {"ticket_ids", "examples"}})
            except Exception:
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES or once:
                    raise RuntimeError("anomaly worker stopped after bounded cycle failures") from None
                if stop_event is not None:
                    stop_event.wait(interval_seconds)
                else:
                    time.sleep(interval_seconds)
                continue
            if once or (stop_event is not None and stop_event.is_set()):
                break
            if stop_event is not None:
                stop_event.wait(interval_seconds)
            else:
                time.sleep(interval_seconds)
    finally:
        lock.release()
        if owned_database:
            database.dispose()
