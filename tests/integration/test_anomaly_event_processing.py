from datetime import datetime, timedelta, timezone

from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session

from backend.app.database.session import TicketBase
from backend.app.models.anomaly import AnomalyProcessedEvent, AnomalyWindowRecord, IncidentAlert, IncidentCandidate, IncidentTicketSuggestion
from backend.app.models.anomaly import IncidentTicketLink
from backend.app.models.ticket import Ticket, TicketEventRecord
from ai_engine.anomaly_detection.event_processor import process_pending_events, record_collection_coverage, register_monitor_scope
from ai_engine.anomaly_detection.train import train_synthetic_isolation_forest


def test_persistent_event_processing_is_idempotent_and_creates_human_review_candidate():
    engine = create_engine("sqlite:///:memory:")
    TicketBase.metadata.create_all(engine)
    base = datetime(2025, 2, 1, 10, tzinfo=timezone.utc)
    with Session(engine, expire_on_commit=False) as session:
        register_monitor_scope(session, lane="INTERNAL_IT", service_key="VPN", active_from=base)
        event_count = 0
        for offset, count in enumerate([1, 2, 3, 1, 2, 3, 1, 2, 20]):
            timestamp = base + timedelta(minutes=5 * offset)
            record_collection_coverage(session, lane="INTERNAL_IT", service_key="VPN", window_start=timestamp, complete=True)
            for _ in range(count):
                ticket = Ticket(lane="INTERNAL_IT", subject="synthetic", description="synthetic", created_at=timestamp, updated_at=timestamp)
                session.add(ticket)
                session.flush()
                session.add(TicketEventRecord(ticket_id=ticket.id, event_type="TicketCreated", occurred_at=timestamp, metadata_json={"lane": "INTERNAL_IT", "service_id": "VPN", "service_provenance": "HUMAN_CONFIRMED", "priority": "HIGH" if count > 10 else "LOW", "status": "OPEN"}))
                event_count += 1
                if offset == 0 and event_count == 1:
                    # Duplicate domain-level creation for one stable ticket ID.
                    session.add(TicketEventRecord(ticket_id=ticket.id, event_type="TicketCreated", occurred_at=timestamp, metadata_json={"lane": "INTERNAL_IT", "service_id": "VPN", "service_provenance": "HUMAN_CONFIRMED"}))
                    event_count += 1
        session.commit()

        counts = process_pending_events(session, now=base + timedelta(hours=2), minimum_history=8)
        assert counts["processed"] == event_count
        assert counts["duplicates"] == 1
        assert counts["windows_evaluated"] == 9
        assert counts["incidents_created"] == 1
        assert counts["alerts_created"] == 1
        incident = session.scalar(select(IncidentCandidate))
        assert incident.status == "SUSPECTED"
        assert incident.ai_recommendation_json["human_confirmation_required"] is True
        assert incident.related_ticket_count == 0
        assert session.scalar(select(func.count()).select_from(IncidentTicketSuggestion)) == 20
        assert session.scalar(select(func.count()).select_from(IncidentTicketLink)) == 0
        assert session.scalar(select(func.count()).select_from(IncidentAlert)) == 1
        assert session.scalar(select(func.count()).select_from(AnomalyProcessedEvent)) == event_count

        replay = process_pending_events(session, now=base + timedelta(hours=2), minimum_history=8)
        assert replay["processed"] == 0
        assert session.scalar(select(func.count()).select_from(IncidentCandidate)) == 1
        assert session.scalar(select(func.count()).select_from(AnomalyWindowRecord)) == 9
        assert session.scalar(select(func.count()).select_from(IncidentAlert)) == 1

        late_ticket = Ticket(lane="INTERNAL_IT", subject="synthetic late", description="synthetic late", created_at=base, updated_at=base)
        session.add(late_ticket)
        session.flush()
        session.add(TicketEventRecord(ticket_id=late_ticket.id, event_type="TicketCreated", occurred_at=base, metadata_json={"lane": "INTERNAL_IT", "service_id": "VPN", "service_provenance": "HUMAN_CONFIRMED"}))
        session.commit()
        late_result = process_pending_events(session, now=base + timedelta(hours=3), minimum_history=8)
        assert late_result["late"] == 1
        assert late_result["windows_evaluated"] == 0
        assert session.scalar(select(func.count()).select_from(IncidentCandidate)) == 1
        assert session.scalar(select(func.count()).select_from(IncidentAlert)) == 1
    engine.dispose()


def test_coverage_materializes_zero_windows_and_missing_data_is_not_zero():
    engine = create_engine("sqlite:///:memory:")
    TicketBase.metadata.create_all(engine)
    base = datetime(2025, 2, 1, 10, tzinfo=timezone.utc)
    with Session(engine, expire_on_commit=False) as session:
        register_monitor_scope(session, lane="INTERNAL_IT", service_key="NETWORK", active_from=base)
        for offset in range(9):
            record_collection_coverage(
                session, lane="INTERNAL_IT", service_key="NETWORK",
                window_start=base + timedelta(minutes=5 * offset), complete=(offset != 8),
            )
        session.commit()
        result = process_pending_events(session, now=base + timedelta(hours=2), minimum_history=8)
        rows = list(session.scalars(select(AnomalyWindowRecord).order_by(AnomalyWindowRecord.window_start)))
        assert result["windows_materialized"] == 9
        assert len(rows) == 9
        assert [row.ticket_count for row in rows] == [0] * 9
        assert all(row.coverage_status == "ZERO_VOLUME" for row in rows[:8])
        assert rows[8].coverage_status == "MISSING_DATA"
        assert rows[8].detector_result_json["state"] == "MISSING_DATA"
        assert rows[8].baseline_json["sample_count"] == 0
        # A window without an explicit coverage assertion is not materialized as zero.
        assert session.scalar(select(AnomalyWindowRecord).where(AnomalyWindowRecord.window_start == base + timedelta(hours=1))) is None
    engine.dispose()


def test_late_event_can_correct_missing_window_only_after_coverage_is_proven():
    engine = create_engine("sqlite:///:memory:")
    TicketBase.metadata.create_all(engine)
    base = datetime(2025, 4, 1, 10, tzinfo=timezone.utc)
    with Session(engine, expire_on_commit=False) as session:
        register_monitor_scope(session, lane="INTERNAL_IT", service_key="VPN", active_from=base)
        record_collection_coverage(session, lane="INTERNAL_IT", service_key="VPN", window_start=base, complete=False)
        session.commit()
        process_pending_events(session, now=base + timedelta(hours=1))
        window = session.scalar(select(AnomalyWindowRecord))
        assert window.coverage_status == "MISSING_DATA"

        ticket = Ticket(lane="INTERNAL_IT", subject="synthetic", description="synthetic", created_at=base, updated_at=base)
        session.add(ticket)
        session.flush()
        event = TicketEventRecord(ticket_id=ticket.id, event_type="TicketCreated", occurred_at=base,
            metadata_json={"lane": "INTERNAL_IT", "service_id": "VPN", "service_provenance": "HUMAN_CONFIRMED"})
        session.add(event)
        session.commit()
        corrected = process_pending_events(session, now=base + timedelta(hours=2))
        assert corrected["late"] == 0
        assert window.ticket_count == 1
        assert window.detector_result_json["state"] == "MISSING_DATA"

        record_collection_coverage(session, lane="INTERNAL_IT", service_key="VPN", window_start=base, complete=True)
        process_pending_events(session, now=base + timedelta(hours=2))
        assert window.coverage_status == "COMPLETE"
        assert window.ticket_count == 1
    engine.dispose()


def test_runtime_isolation_forest_is_executed_in_persistent_window_processor():
    engine = create_engine("sqlite:///:memory:")
    TicketBase.metadata.create_all(engine)
    base = datetime(2025, 5, 1, 10, tzinfo=timezone.utc)
    feature_names = ("ticket_count", "high_priority_ratio", "negative_sentiment_ratio", "reopen_rate")
    training = [{"ticket_count": float(i % 6 + 1), "high_priority_ratio": 0.05,
                 "negative_sentiment_ratio": 0.03, "reopen_rate": 0.01} for i in range(80)]
    candidate = train_synthetic_isolation_forest(training, feature_names=feature_names).detector
    with Session(engine, expire_on_commit=False) as session:
        register_monitor_scope(session, lane="INTERNAL_IT", service_key="VPN", active_from=base)
        for offset, volume in enumerate([1, 2, 1, 2, 1, 2, 1, 2, 18]):
            start = base + timedelta(minutes=5 * offset)
            record_collection_coverage(session, lane="INTERNAL_IT", service_key="VPN", window_start=start, complete=True)
            for _ in range(volume):
                ticket = Ticket(lane="INTERNAL_IT", subject="synthetic", description="synthetic", created_at=start, updated_at=start)
                session.add(ticket)
                session.flush()
                session.add(TicketEventRecord(ticket_id=ticket.id, event_type="TicketCreated", occurred_at=start,
                    metadata_json={"lane": "INTERNAL_IT", "service_id": "VPN", "service_provenance": "HUMAN_CONFIRMED",
                                   "priority": "HIGH", "status": "OPEN"}))
        session.commit()
        result = process_pending_events(session, now=base + timedelta(hours=2), isolation_forest=candidate,
                                       isolation_forest_state="AVAILABLE")
        assert result["windows_evaluated"] == 9
        windows = list(session.scalars(select(AnomalyWindowRecord).order_by(AnomalyWindowRecord.window_start)))
        last = windows[-1].detector_result_json
        assert last["isolation_forest_state"] in {"ANOMALOUS", "NORMAL"}
        assert any(item["detector_id"] == "ISOLATION_FOREST" for item in last["results"])
        assert "confidence" not in last["results"][-1]
    engine.dispose()


def test_processor_batch_limit_is_explicit():
    engine = create_engine("sqlite:///:memory:")
    TicketBase.metadata.create_all(engine)
    with Session(engine) as session:
        try:
            process_pending_events(session, batch_size=501)
        except ValueError as exc:
            assert "batch_size" in str(exc)
        else:
            raise AssertionError("oversized event batch was accepted")
    engine.dispose()
