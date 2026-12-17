from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select

from backend.app.database.session import TicketBase, TicketDatabase
from backend.app.models.anomaly import AnomalyProcessedEvent, AnomalyWindowRecord, AnomalyWorkerHeartbeat
from ai_engine.anomaly_detection.event_processor import register_monitor_scope
from backend.app.services.anomaly_worker import run_cycle


def test_worker_materializes_bounded_covered_empty_windows_and_is_restart_safe():
    database = TicketDatabase("sqlite:///:memory:")
    TicketBase.metadata.create_all(database.engine)
    base = datetime(2025, 3, 1, 10, tzinfo=timezone.utc)
    with database.session() as session:
        register_monitor_scope(session, lane="INTERNAL_IT", service_key="NETWORK", active_from=base)
        session.commit()

    first = run_cycle(database, now=base + timedelta(hours=1))
    with database.session() as session:
        count_after_first = session.scalar(select(func.count()).select_from(AnomalyWindowRecord))
        heartbeat = session.get(AnomalyWorkerHeartbeat, "acss-anomaly-worker-v1")
        assert heartbeat is not None and heartbeat.status == "AVAILABLE"
        assert heartbeat.last_successful_cycle_at is not None
        assert heartbeat.processing_lag_seconds is not None
    second = run_cycle(database, now=base + timedelta(hours=1))
    with database.session() as session:
        count_after_second = session.scalar(select(func.count()).select_from(AnomalyWindowRecord))
        rows = list(session.scalars(select(AnomalyWindowRecord)))
    assert count_after_first == count_after_second
    assert count_after_first > 0
    assert all(row.ticket_count == 0 for row in rows)
    assert all(row.coverage_status in {"ZERO_VOLUME", "OPEN_WINDOW"} for row in rows)
    assert first["isolation_forest_state"] == "UNAVAILABLE"
    assert second["windows_materialized"] == 0
    database.dispose()


def test_worker_cycle_failure_records_safe_failure_heartbeat(monkeypatch):
    import backend.app.services.anomaly_worker as worker

    database = TicketDatabase("sqlite:///:memory:")
    TicketBase.metadata.create_all(database.engine)

    def fail(*args, **kwargs):
        raise RuntimeError("synthetic internal diagnostic must not persist")

    monkeypatch.setattr(worker, "process_pending_events", fail)
    try:
        run_cycle(database, now=datetime(2025, 3, 1, 10, tzinfo=timezone.utc))
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected synthetic worker failure")
    with database.session() as session:
        heartbeat = session.get(AnomalyWorkerHeartbeat, "acss-anomaly-worker-v1")
        assert heartbeat is not None
        assert heartbeat.status == "FAILED"
        assert heartbeat.consecutive_failures == 1
        assert heartbeat.diagnostic_code == "CYCLE_FAILED"
    database.dispose()


def test_heartbeat_failure_rolls_back_the_cycle_before_failure_record(monkeypatch):
    import backend.app.services.anomaly_worker as worker

    database = TicketDatabase("sqlite:///:memory:")
    TicketBase.metadata.create_all(database.engine)
    base = datetime(2025, 3, 1, 10, tzinfo=timezone.utc)
    with database.session() as session:
        register_monitor_scope(session, lane="INTERNAL_IT", service_key="NETWORK", active_from=base)
        session.commit()

    original = worker._update_heartbeat

    def fail_success_heartbeat(session, *, status, result=None, diagnostic_code=None):
        if status == "AVAILABLE":
            raise RuntimeError("synthetic heartbeat outage")
        original(session, status=status, result=result, diagnostic_code=diagnostic_code)

    monkeypatch.setattr(worker, "_update_heartbeat", fail_success_heartbeat)
    try:
        run_cycle(database, now=base + timedelta(minutes=30))
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected heartbeat write failure")
    with database.session() as session:
        assert session.scalar(select(func.count()).select_from(AnomalyWindowRecord)) == 0
        assert session.scalar(select(func.count()).select_from(AnomalyProcessedEvent)) == 0
        heartbeat = session.get(AnomalyWorkerHeartbeat, "acss-anomaly-worker-v1")
        assert heartbeat is not None and heartbeat.status == "FAILED"
        assert heartbeat.diagnostic_code == "CYCLE_FAILED"
    database.dispose()


def test_worker_does_not_declare_coverage_before_unaligned_scope_activation():
    from sqlalchemy import select

    from backend.app.models.anomaly import AnomalyCollectionCoverage, AnomalyMonitorScope

    database = TicketDatabase("sqlite:///:memory:")
    TicketBase.metadata.create_all(database.engine)
    activated = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(minutes=62) + timedelta(minutes=2)
    with database.session() as session:
        session.add(AnomalyMonitorScope(
            lane="INTERNAL_IT", service_key="UNALIGNED", service_provenance="HUMAN_CONFIRMED",
            active_from=activated,
        ))
        session.commit()

    result = run_cycle(database, now=datetime.now(timezone.utc), window_minutes=5)
    with database.session() as session:
        coverage = list(session.scalars(select(AnomalyCollectionCoverage)))
        assert result["coverage_intervals_checked"] > 0
        assert coverage
        from ai_engine.anomaly_detection.event_processor import _as_utc

        assert all(_as_utc(item.window_start) >= activated for item in coverage)
    database.dispose()
