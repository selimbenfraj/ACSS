"""Persistent, content-minimized anomaly processing and incident records."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import DateTime, ForeignKey, Index, Integer, JSON, String, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.session import TicketBase


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AnomalyProcessedEvent(TicketBase):
    __tablename__ = "acss_anomaly_processed_events"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    processed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    outcome: Mapped[str] = mapped_column(String(32), nullable=False)


class AnomalyWindowRecord(TicketBase):
    __tablename__ = "acss_anomaly_windows"
    __table_args__ = (
        UniqueConstraint("lane", "service_key", "window_start", "window_minutes", name="uq_acss_anomaly_window"),
        Index("ix_acss_anomaly_windows_scope_time", "lane", "service_key", "window_start"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    lane: Mapped[str] = mapped_column(String(32), nullable=False)
    service_key: Mapped[str] = mapped_column(String(96), nullable=False)
    service_provenance: Mapped[str] = mapped_column(String(24), nullable=False, default="UNKNOWN")
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    window_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    ticket_count: Mapped[int] = mapped_column(Integer, nullable=False)
    update_activity_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    features_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    detector_result_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    baseline_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    # UNKNOWN historical rows are deliberately excluded from baselines until
    # their collection coverage can be demonstrated.
    coverage_status: Mapped[str] = mapped_column(String(24), nullable=False, default="MISSING_DATA")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class AnomalyMonitorScope(TicketBase):
    """An explicitly monitored lane/service pair; no Cartesian scope expansion."""

    __tablename__ = "acss_anomaly_monitor_scopes"
    __table_args__ = (UniqueConstraint("lane", "service_key", name="uq_acss_anomaly_scope"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    lane: Mapped[str] = mapped_column(String(32), nullable=False)
    service_key: Mapped[str] = mapped_column(String(96), nullable=False)
    service_provenance: Mapped[str] = mapped_column(String(24), nullable=False, default="HUMAN_CONFIRMED")
    active_from: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    stopped_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AnomalyCollectionCoverage(TicketBase):
    """Explicit, bounded collection-coverage declaration for one aligned window."""

    __tablename__ = "acss_anomaly_collection_coverage"
    __table_args__ = (
        UniqueConstraint("lane", "service_key", "window_start", "window_minutes", name="uq_acss_anomaly_coverage"),
        Index("ix_acss_anomaly_coverage_window", "lane", "service_key", "window_start"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    lane: Mapped[str] = mapped_column(String(32), nullable=False)
    service_key: Mapped[str] = mapped_column(String(96), nullable=False)
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    window_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    coverage_complete: Mapped[bool] = mapped_column(nullable=False)
    declared_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class AnomalyWorkerHeartbeat(TicketBase):
    """Aggregate-only process heartbeat and bounded cycle health indicators."""

    __tablename__ = "acss_anomaly_worker_heartbeat"
    worker_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    last_successful_cycle_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    processing_lag_seconds: Mapped[float | None] = mapped_column()
    cycle_duration_ms: Mapped[float | None] = mapped_column()
    processed_events: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    consecutive_failures: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    isolation_forest_state: Mapped[str] = mapped_column(String(24), nullable=False, default="UNAVAILABLE")
    diagnostic_code: Mapped[str | None] = mapped_column(String(48))


class IncidentCandidate(TicketBase):
    __tablename__ = "acss_incident_candidates"
    __table_args__ = (
        UniqueConstraint("dedupe_key", name="uq_acss_incident_dedupe_key"),
        Index("ix_acss_incident_candidates_lane_status", "lane", "status"),
    )
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    dedupe_key: Mapped[str] = mapped_column(String(64), nullable=False)
    lane: Mapped[str] = mapped_column(String(32), nullable=False)
    service_key: Mapped[str] = mapped_column(String(96), nullable=False)
    service_provenance: Mapped[str] = mapped_column(String(24), nullable=False, default="UNKNOWN")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="SUSPECTED")
    severity: Mapped[str] = mapped_column(String(16), nullable=False, default="LOW")
    first_observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    last_observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    related_ticket_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    ai_recommendation_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    human_decision_json: Mapped[list[dict] | None] = mapped_column(JSON)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)


class IncidentTicketLink(TicketBase):
    __tablename__ = "acss_incident_ticket_links"
    __table_args__ = (UniqueConstraint("incident_id", "ticket_id", name="uq_acss_incident_ticket"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    incident_id: Mapped[str] = mapped_column(ForeignKey("acss_incident_candidates.id", ondelete="CASCADE"), nullable=False)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("acss_tickets.id", ondelete="CASCADE"), nullable=False)
    linked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class IncidentTicketSuggestion(TicketBase):
    """Unconfirmed, same-scope ticket suggestion, distinct from incident membership."""

    __tablename__ = "acss_incident_ticket_suggestions"
    __table_args__ = (UniqueConstraint("incident_id", "ticket_id", name="uq_acss_incident_ticket_suggestion"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    incident_id: Mapped[str] = mapped_column(ForeignKey("acss_incident_candidates.id", ondelete="CASCADE"), nullable=False)
    ticket_id: Mapped[str] = mapped_column(ForeignKey("acss_tickets.id", ondelete="CASCADE"), nullable=False)
    lane: Mapped[str] = mapped_column(String(32), nullable=False)
    service_key: Mapped[str] = mapped_column(String(96), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="SUGGESTED")
    reason_code: Mapped[str] = mapped_column(String(48), nullable=False, default="SAME_ANOMALOUS_WINDOW")
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reviewed_by: Mapped[str | None] = mapped_column(String(128))
    incident: Mapped[IncidentCandidate] = relationship(backref="ticket_suggestions")


class IncidentAlert(TicketBase):
    __tablename__ = "acss_incident_alerts"
    __table_args__ = (Index("ix_acss_incident_alerts_status_created", "status", "created_at"),)
    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    incident_id: Mapped[str] = mapped_column(ForeignKey("acss_incident_candidates.id", ondelete="CASCADE"), nullable=False)
    lane: Mapped[str] = mapped_column(String(32), nullable=False)
    severity: Mapped[str] = mapped_column(String(16), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="OPEN")
    explanation: Mapped[str] = mapped_column(String(500), nullable=False)
    evidence_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    acknowledged_by: Mapped[str | None] = mapped_column(String(128))
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)
