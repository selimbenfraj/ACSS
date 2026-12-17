"""Bounded, restart-safe processing for persisted ACSS ticket lifecycle events.

This is local periodic polling, not distributed streaming. Event claims, window
updates and checkpoints share one database transaction.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from ai_engine.anomaly_detection.detector import AnomalySignalEngine, EWMA, RobustMAD, RollingZScore
from ai_engine.anomaly_detection.feature_engineering import historical_baseline
from backend.app.models.anomaly import (AnomalyCollectionCoverage, AnomalyMonitorScope, AnomalyProcessedEvent,
    AnomalyWindowRecord, IncidentCandidate, IncidentAlert, IncidentTicketSuggestion)
from backend.app.models.ticket import TicketEventRecord
from ai_engine.anomaly_detection.service_taxonomy import SERVICES


SUPPORTED_EVENTS = {"TicketCreated", "TicketUpdated", "TicketTriaged", "TicketAssigned", "TicketResolved", "TicketReopened", "AgentRecommendationOverridden", "AgentRecommendationReviewed"}
WINDOW_MINUTES = 5
MAX_BATCH_SIZE = 500
MAX_WINDOW_BACKFILL = 500
ACTIVE_INCIDENT_STATES = ("SUSPECTED", "CONFIRMED", "INVESTIGATING", "MITIGATED")


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def validate_event(record: TicketEventRecord) -> tuple[str, datetime, str, str, str]:
    if record.event_type not in SUPPORTED_EVENTS:
        raise ValueError("unsupported ticket event type")
    metadata = record.metadata_json if isinstance(record.metadata_json, dict) else {}
    lane = metadata.get("lane")
    if lane not in {"INTERNAL_IT", "EXTERNAL_CUSTOMER"}:
        raise ValueError("ticket event does not contain a trusted lane")
    occurred_at = record.occurred_at
    if occurred_at.tzinfo is None or occurred_at.utcoffset() is None:
        # SQLite returns naive UTC values for timezone-aware columns.
        occurred_at = occurred_at.replace(tzinfo=timezone.utc)
    occurred_at = occurred_at.astimezone(timezone.utc)
    service = metadata.get("service_id")
    provenance = metadata.get("service_provenance")
    if provenance not in {"HUMAN_CONFIRMED", "TRUSTED_SOURCE"} or not isinstance(service, str) or service not in SERVICES[lane] or service == "UNSPECIFIED":
        # Do not collapse unrelated tickets into one UNSPECIFIED incident scope.
        service = "UNKNOWN:" + sha256(record.ticket_id.encode("utf-8")).hexdigest()[:24]
        provenance = "UNKNOWN"
    return record.event_type, occurred_at, lane, service, provenance


def _aligned_window_start(value: datetime, window_minutes: int) -> datetime:
    if window_minutes < 1 or window_minutes > 1440:
        raise ValueError("window_minutes must be between 1 and 1440")
    value = _as_utc(value)
    minute_of_day = value.hour * 60 + value.minute
    aligned = minute_of_day - minute_of_day % window_minutes
    return value.replace(hour=aligned // 60, minute=aligned % 60, second=0, microsecond=0)


def register_monitor_scope(session: Session, *, lane: str, service_key: str, active_from: datetime,
                           service_provenance: str = "HUMAN_CONFIRMED") -> AnomalyMonitorScope:
    """Explicitly activate one lane/service scope; no implicit Cartesian scopes."""
    if lane not in {"INTERNAL_IT", "EXTERNAL_CUSTOMER"} or service_key not in SERVICES[lane] - {"UNSPECIFIED"} or service_provenance not in {"HUMAN_CONFIRMED", "TRUSTED_SOURCE"}:
        raise ValueError("a supported lane and explicit service are required")
    existing = session.scalar(select(AnomalyMonitorScope).where(AnomalyMonitorScope.lane == lane, AnomalyMonitorScope.service_key == service_key))
    if existing is not None:
        if existing.stopped_at is not None:
            raise ValueError("stopped monitor scopes cannot be silently reactivated")
        return existing
    scope = AnomalyMonitorScope(lane=lane, service_key=service_key, service_provenance=service_provenance, active_from=_as_utc(active_from))
    session.add(scope)
    session.flush()
    return scope


def stop_monitor_scope(session: Session, *, lane: str, service_key: str, stopped_at: datetime) -> None:
    scope = session.scalar(select(AnomalyMonitorScope).where(AnomalyMonitorScope.lane == lane, AnomalyMonitorScope.service_key == service_key))
    if scope is None:
        raise ValueError("monitor scope does not exist")
    stop = _as_utc(stopped_at)
    if stop < _as_utc(scope.active_from):
        raise ValueError("scope stop time precedes activation")
    scope.stopped_at = stop


def record_collection_coverage(session: Session, *, lane: str, service_key: str, window_start: datetime,
                               window_minutes: int = WINDOW_MINUTES, complete: bool) -> AnomalyCollectionCoverage:
    """Record an explicit upstream completeness assertion for one aligned interval."""
    start = _aligned_window_start(window_start, window_minutes)
    scope = session.scalar(select(AnomalyMonitorScope).where(AnomalyMonitorScope.lane == lane, AnomalyMonitorScope.service_key == service_key))
    if scope is None or start < _as_utc(scope.active_from) or (scope.stopped_at is not None and start + timedelta(minutes=window_minutes) > _as_utc(scope.stopped_at)):
        raise ValueError("coverage requires an active, explicitly registered monitor scope")
    item = session.scalar(select(AnomalyCollectionCoverage).where(
        AnomalyCollectionCoverage.lane == lane, AnomalyCollectionCoverage.service_key == service_key,
        AnomalyCollectionCoverage.window_start == start, AnomalyCollectionCoverage.window_minutes == window_minutes,
    ))
    if item is not None:
        if item.coverage_complete and not complete:
            raise ValueError("complete collection coverage cannot be silently revoked")
        if not item.coverage_complete and complete:
            window = session.scalar(select(AnomalyWindowRecord).where(
                AnomalyWindowRecord.lane == lane, AnomalyWindowRecord.service_key == service_key,
                AnomalyWindowRecord.window_start == start, AnomalyWindowRecord.window_minutes == window_minutes,
            ))
            if window is not None and window.detector_result_json.get("state") != "MISSING_DATA":
                raise ValueError("coverage correction is allowed only for an explicitly missing-data window")
            item.coverage_complete = True
            if window is not None:
                window.detector_result_json = {}
                window.baseline_json = {}
                window.coverage_status = "OPEN_WINDOW"
        return item
    item = AnomalyCollectionCoverage(lane=lane, service_key=service_key, window_start=start,
                                     window_minutes=window_minutes, coverage_complete=complete)
    session.add(item)
    session.flush()
    return item


def process_pending_events(session: Session, *, now: datetime | None = None,
                           batch_size: int = 200, minimum_history: int = 8,
                           allowed_lateness: timedelta = timedelta(minutes=5),
                           window_minutes: int = WINDOW_MINUTES,
                           isolation_forest=None, isolation_forest_state: str | None = None,
                           commit: bool = True) -> dict[str, int]:
    """Idempotently consume at most ``batch_size`` rows and evaluate closed windows."""
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise ValueError(f"batch_size must be between 1 and {MAX_BATCH_SIZE}")
    if not 1 <= window_minutes <= 1440:
        raise ValueError("window_minutes must be between 1 and 1440")
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None or current.utcoffset() is None:
        raise ValueError("now must be timezone-aware")
    current = current.astimezone(timezone.utc)
    rows = list(session.scalars(
        select(TicketEventRecord)
        .outerjoin(AnomalyProcessedEvent, AnomalyProcessedEvent.id == TicketEventRecord.id)
        .where(AnomalyProcessedEvent.id.is_(None))
        .order_by(TicketEventRecord.occurred_at, TicketEventRecord.id)
        .limit(batch_size)
    ))
    counts = {"processed": 0, "duplicates": 0, "late": 0, "invalid": 0, "windows_materialized": 0, "windows_evaluated": 0, "incidents_created": 0, "alerts_created": 0, "ticket_suggestions_created": 0}
    for record in rows:
        try:
            event_type, occurred, lane, service, service_provenance = validate_event(record)
        except ValueError:
            session.add(AnomalyProcessedEvent(id=record.id, outcome="INVALID"))
            counts["invalid"] += 1
            continue
        width = timedelta(minutes=window_minutes)
        start = _aligned_window_start(occurred, window_minutes)
        window = session.scalar(select(AnomalyWindowRecord).where(
            AnomalyWindowRecord.lane == lane,
            AnomalyWindowRecord.service_key == service,
            AnomalyWindowRecord.window_start == start,
            AnomalyWindowRecord.window_minutes == window_minutes,
        ))
        recoverable_missing = window is not None and window.detector_result_json.get("state") == "MISSING_DATA"
        if occurred < current - allowed_lateness - width and window is not None and window.detector_result_json and not recoverable_missing:
            session.add(AnomalyProcessedEvent(id=record.id, outcome="LATE"))
            counts["late"] += 1
            counts["processed"] += 1
            continue
        if window is None:
            window = AnomalyWindowRecord(id=str(uuid4()), lane=lane, service_key=service,
                                         service_provenance=service_provenance,
                                         window_start=start, window_minutes=window_minutes,
                                         ticket_count=0, update_activity_count=0,
                                         features_json={"ticket_ids": [], "tickets": {}}, detector_result_json={}, baseline_json={},
                                         coverage_status="OPEN_WINDOW")
            session.add(window)
            session.flush()
        elif recoverable_missing:
            # Keep a bounded late event available for an explicit coverage
            # correction; it cannot influence a baseline while coverage is absent.
            window.detector_result_json = {}
            window.baseline_json = {}
            window.coverage_status = "OPEN_WINDOW"
        if event_type == "TicketCreated":
            ticket_ids = set(window.features_json.get("ticket_ids", []))
            if record.ticket_id in ticket_ids:
                counts["duplicates"] += 1
            else:
                ticket_ids.add(record.ticket_id)
                snapshots = dict(window.features_json.get("tickets", {}))
                metadata = record.metadata_json if isinstance(record.metadata_json, dict) else {}
                snapshots[record.ticket_id] = {
                    "priority": metadata.get("priority") if metadata.get("priority") in {"LOW", "MEDIUM", "HIGH", "CRITICAL"} else None,
                    "category": metadata.get("category") if isinstance(metadata.get("category"), str) else None,
                    "team": metadata.get("routing_team") if isinstance(metadata.get("routing_team"), str) else None,
                    "sentiment": metadata.get("sentiment") if metadata.get("sentiment") in {"POSITIVE", "NEUTRAL", "NEGATIVE"} else None,
                    "status": metadata.get("status") if isinstance(metadata.get("status"), str) else None,
                }
                window.features_json = {"ticket_ids": sorted(ticket_ids), "tickets": snapshots}
                window.ticket_count = len(ticket_ids)
        else:
            window.update_activity_count += 1
            if event_type == "TicketReopened":
                reopened = set(window.features_json.get("reopened_ticket_ids", []))
                reopened.add(record.ticket_id)
                window.features_json = {**window.features_json, "reopened_ticket_ids": sorted(reopened)}
        session.add(AnomalyProcessedEvent(id=record.id, outcome="PROCESSED"))
        counts["processed"] += 1
    session.flush()

    # Materialize only explicitly declared, bounded coverage intervals. A gap in
    # event rows without a coverage assertion remains MISSING_DATA, never zero.
    coverage_rows = list(session.scalars(select(AnomalyCollectionCoverage).where(
        AnomalyCollectionCoverage.window_minutes == window_minutes,
        AnomalyCollectionCoverage.window_start <= current - timedelta(minutes=window_minutes),
    ).order_by(AnomalyCollectionCoverage.window_start).limit(min(batch_size, MAX_WINDOW_BACKFILL))))
    for coverage in coverage_rows:
        window = session.scalar(select(AnomalyWindowRecord).where(
            AnomalyWindowRecord.lane == coverage.lane, AnomalyWindowRecord.service_key == coverage.service_key,
            AnomalyWindowRecord.window_start == coverage.window_start, AnomalyWindowRecord.window_minutes == coverage.window_minutes,
        ))
        if window is None:
            scope = session.scalar(select(AnomalyMonitorScope).where(AnomalyMonitorScope.lane == coverage.lane, AnomalyMonitorScope.service_key == coverage.service_key))
            window = AnomalyWindowRecord(lane=coverage.lane, service_key=coverage.service_key,
                service_provenance=scope.service_provenance if scope is not None else "UNKNOWN",
                window_start=coverage.window_start, window_minutes=coverage.window_minutes, ticket_count=0,
                update_activity_count=0, features_json={"ticket_ids": [], "tickets": {}},
                detector_result_json={}, baseline_json={}, coverage_status="OPEN_WINDOW")
            session.add(window)
            session.flush()
            counts["windows_materialized"] += 1

    cutoff = current - allowed_lateness
    # Do not evaluate old windows while the bounded event batch has left earlier
    # in-scope events pending; this prevents an incomplete batch from closing a window.
    pending_old = session.scalar(select(TicketEventRecord.id).outerjoin(
        AnomalyProcessedEvent, AnomalyProcessedEvent.id == TicketEventRecord.id
    ).where(AnomalyProcessedEvent.id.is_(None), TicketEventRecord.occurred_at <= cutoff - timedelta(minutes=window_minutes)).limit(1))
    closed = [] if pending_old else list(session.scalars(select(AnomalyWindowRecord).where(
        AnomalyWindowRecord.coverage_status == "OPEN_WINDOW",
        AnomalyWindowRecord.window_minutes == window_minutes,
        AnomalyWindowRecord.window_start <= cutoff - timedelta(minutes=window_minutes),
    ).order_by(AnomalyWindowRecord.window_start).limit(batch_size)))
    engine = AnomalySignalEngine([RollingZScore(minimum_history=minimum_history), RobustMAD(minimum_history=minimum_history), EWMA(minimum_history=minimum_history)], required_votes=2)
    for window in closed:
        coverage = session.scalar(select(AnomalyCollectionCoverage).where(
            AnomalyCollectionCoverage.lane == window.lane,
            AnomalyCollectionCoverage.service_key == window.service_key,
            AnomalyCollectionCoverage.window_start == window.window_start,
            AnomalyCollectionCoverage.window_minutes == window.window_minutes,
        ))
        if coverage is None or not coverage.coverage_complete:
            window.coverage_status = "MISSING_DATA"
            window.detector_result_json = {"state": "MISSING_DATA", "results": [], "reason": "collection coverage was not established"}
            window.baseline_json = {"status": "MISSING_DATA", "version": "rolling-v2", "sample_count": 0}
            counts["windows_evaluated"] += 1
            continue
        window.coverage_status = "ZERO_VOLUME" if window.ticket_count == 0 else "COMPLETE"
        history_rows = list(session.scalars(select(AnomalyWindowRecord).where(
            AnomalyWindowRecord.lane == window.lane,
            AnomalyWindowRecord.service_key == window.service_key,
            AnomalyWindowRecord.window_start < window.window_start,
            AnomalyWindowRecord.window_minutes == window.window_minutes,
            AnomalyWindowRecord.coverage_status.in_(("COMPLETE", "ZERO_VOLUME", "INSUFFICIENT_HISTORY")),
        ).order_by(AnomalyWindowRecord.window_start.desc()).limit(30)))
        history_rows.reverse()
        window_start = _as_utc(window.window_start)
        baseline = historical_baseline(
            [(_as_utc(row.window_start), float(row.ticket_count)) for row in history_rows],
            evaluated_at=window_start, minimum_samples=minimum_history,
        )
        if baseline.status != "READY":
            window.baseline_json = {"status": baseline.status, "version": baseline.version, "sample_count": baseline.sample_count}
            snapshots = list(window.features_json.get("tickets", {}).values())
            window.features_json["aggregate"] = _aggregate_snapshot_features(snapshots, reopened_count=len(window.features_json.get("reopened_ticket_ids", [])))
            window.detector_result_json = {"state": "INSUFFICIENT_HISTORY", "results": []}
            counts["windows_evaluated"] += 1
            continue
        prior_values = [float(row.ticket_count) for row in history_rows]
        results = engine.evaluate(prior_values, float(window.ticket_count), evaluated_at=window_start)
        snapshots = list(window.features_json.get("tickets", {}).values())
        window.features_json["aggregate"] = _aggregate_snapshot_features(snapshots, reopened_count=len(window.features_json.get("reopened_ticket_ids", [])))
        window.baseline_json = {"status": baseline.status, "version": baseline.version, "sample_count": baseline.sample_count, "expected_mean": baseline.expected_mean, "median": baseline.median, "standard_deviation": baseline.standard_deviation, "mad": baseline.mad}
        detector_results = [item.as_dict() for item in results.detector_results]
        forest_result = None
        if isolation_forest is not None:
            sample_size = max(window.ticket_count, 1)
            sentiment_n = int(window.features_json.get("aggregate", {}).get("sentiment_available_count", 0))
            sample = {
                "ticket_count": float(window.ticket_count),
                "high_priority_ratio": float(window.features_json.get("aggregate", {}).get("high_priority_count", 0)) / sample_size,
                "negative_sentiment_ratio": float(window.features_json.get("aggregate", {}).get("negative_sentiment_count", 0)) / max(sentiment_n, 1),
                "reopen_rate": float(window.features_json.get("aggregate", {}).get("reopened_count", 0)) / sample_size,
            }
            forest_result = isolation_forest.evaluate_features(sample, evaluated_at=window_start).as_dict()
            detector_results.append(forest_result)
        window.detector_result_json = {"state": results.state.value, "policy_version": results.policy_version, "anomaly_votes": results.anomaly_votes, "required_votes": results.required_votes, "results": detector_results, "isolation_forest_state": forest_result.get("state") if forest_result else (isolation_forest_state or "NOT_CONFIGURED")}
        counts["windows_evaluated"] += 1
        if results.state.value != "ANOMALOUS":
            continue
        incident = session.scalar(select(IncidentCandidate).where(
            IncidentCandidate.lane == window.lane,
            IncidentCandidate.service_key == window.service_key,
            IncidentCandidate.status.in_(ACTIVE_INCIDENT_STATES),
        ).order_by(IncidentCandidate.created_at.desc()).limit(1))
        dedupe = sha256(f"{window.lane}|{window.service_key}|{window.window_start.isoformat()}".encode()).hexdigest()
        if incident is None:
            incident = session.scalar(select(IncidentCandidate).where(IncidentCandidate.dedupe_key == dedupe))
        if incident is None:
            incident = IncidentCandidate(id=str(uuid4()), dedupe_key=dedupe, lane=window.lane, service_key=window.service_key, service_provenance=window.service_provenance, status="SUSPECTED", severity="LOW", first_observed_at=window.window_start, last_observed_at=window.window_start, related_ticket_count=0, ai_recommendation_json={"policy_version": results.policy_version, "severity_status": "UNAPPROVED_DEVELOPMENT_DEFAULT", "human_confirmation_required": True})
            session.add(incident)
            session.flush()
            counts["incidents_created"] += 1
        else:
            incident.last_observed_at = max(_as_utc(incident.last_observed_at), window_start)
            incident.related_ticket_count += 0
            incident.version += 1
        for ticket_id in window.features_json.get("ticket_ids", []):
            existing = session.scalar(select(IncidentTicketSuggestion.id).where(IncidentTicketSuggestion.incident_id == incident.id, IncidentTicketSuggestion.ticket_id == ticket_id))
            if existing is None:
                session.add(IncidentTicketSuggestion(incident_id=incident.id, ticket_id=ticket_id,
                    lane=window.lane, service_key=window.service_key, status="SUGGESTED",
                    reason_code="SAME_ANOMALOUS_WINDOW"))
                counts["ticket_suggestions_created"] += 1
        open_alert = session.scalar(select(IncidentAlert).where(IncidentAlert.incident_id == incident.id, IncidentAlert.status.in_(("OPEN", "ACKNOWLEDGED", "INVESTIGATING"))).order_by(IncidentAlert.created_at.desc()))
        evidence = {"window_start": window_start.isoformat(), "ticket_count": window.ticket_count, "baseline_mean": baseline.expected_mean, "policy_version": results.policy_version}
        if open_alert is None:
            session.add(IncidentAlert(id=str(uuid4()), incident_id=incident.id, lane=window.lane, severity=incident.severity, status="OPEN", explanation="Aggregate ticket volume exceeded the development anomaly policy", evidence_json=evidence))
            counts["alerts_created"] += 1
        else:
            open_alert.severity = incident.severity
            open_alert.evidence_json = evidence
    if commit:
        session.commit()
    return counts


def _aggregate_snapshot_features(snapshots: list[dict], *, reopened_count: int = 0) -> dict[str, object]:
    total = len(snapshots)
    category_counts: dict[str, int] = {}
    team_counts: dict[str, int] = {}
    for snapshot in snapshots:
        category = snapshot.get("category")
        team = snapshot.get("team")
        if category:
            category_counts[category] = category_counts.get(category, 0) + 1
        if team:
            team_counts[team] = team_counts.get(team, 0) + 1
    sentiment_values = [item.get("sentiment") for item in snapshots if item.get("sentiment") in {"POSITIVE", "NEUTRAL", "NEGATIVE"}]
    return {
        "high_priority_count": sum(item.get("priority") == "HIGH" for item in snapshots),
        "critical_priority_count": sum(item.get("priority") == "CRITICAL" for item in snapshots),
        "negative_sentiment_count": sum(value == "NEGATIVE" for value in sentiment_values),
        "sentiment_available_count": len(sentiment_values),
        "unresolved_count": sum(item.get("status") not in {"RESOLVED", "CLOSED"} for item in snapshots),
        "reopened_count": reopened_count,
        "category_counts": category_counts,
        "team_counts": team_counts,
        "requester_count": None,
        "sample_size": total,
    }
