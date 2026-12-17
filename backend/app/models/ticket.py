"""Application-owned ticket, triage, human decision, and event records."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import DateTime, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.session import TicketBase


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Ticket(TicketBase):
    __tablename__ = "acss_tickets"
    __table_args__ = (
        Index("ix_acss_tickets_lane_status", "lane", "status"),
        Index("ix_acss_tickets_priority", "approved_priority"),
        Index("ix_acss_tickets_team", "assigned_team"),
        UniqueConstraint("idempotency_key", name="uq_acss_tickets_idempotency"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    lane: Mapped[str] = mapped_column(String(32), nullable=False)
    language_code: Mapped[str | None] = mapped_column(String(16))
    requester_ref: Mapped[str | None] = mapped_column(String(128))
    subject: Mapped[str] = mapped_column(String(300), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="OPEN")
    approved_category: Mapped[str | None] = mapped_column(String(64))
    approved_priority: Mapped[str | None] = mapped_column(String(16))
    assigned_team: Mapped[str | None] = mapped_column(String(96))
    service_id: Mapped[str | None] = mapped_column(String(96))
    service_provenance: Mapped[str] = mapped_column(String(24), nullable=False, default="UNKNOWN")
    ai_service_suggestion: Mapped[str | None] = mapped_column(String(96))
    assigned_agent_ref: Mapped[str | None] = mapped_column(String(128))
    approved_sentiment: Mapped[str | None] = mapped_column(String(16))
    resolution: Mapped[str | None] = mapped_column(Text)
    affected_users: Mapped[int | None] = mapped_column(Integer)
    idempotency_key: Mapped[str | None] = mapped_column(String(128))
    request_digest: Mapped[str | None] = mapped_column(String(64))
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, onupdate=utc_now)

    triages: Mapped[list["TicketTriage"]] = relationship(back_populates="ticket", cascade="all, delete-orphan")
    decisions: Mapped[list["AgentDecision"]] = relationship(back_populates="ticket", cascade="all, delete-orphan")
    events: Mapped[list["TicketEventRecord"]] = relationship(back_populates="ticket", cascade="all, delete-orphan")


class TicketTriage(TicketBase):
    __tablename__ = "acss_ticket_triages"
    __table_args__ = (Index("ix_acss_ticket_triages_ticket_created", "ticket_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    ticket_id: Mapped[str] = mapped_column(ForeignKey("acss_tickets.id", ondelete="CASCADE"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    duration_ms: Mapped[float] = mapped_column(nullable=False)
    requires_manual_review: Mapped[bool] = mapped_column(nullable=False)
    recommendation: Mapped[dict] = mapped_column(JSON, nullable=False)
    ticket: Mapped[Ticket] = relationship(back_populates="triages")


class AgentDecision(TicketBase):
    __tablename__ = "acss_agent_decisions"
    __table_args__ = (Index("ix_acss_agent_decisions_ticket_time", "ticket_id", "decided_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    ticket_id: Mapped[str] = mapped_column(ForeignKey("acss_tickets.id", ondelete="CASCADE"), nullable=False)
    triage_id: Mapped[str | None] = mapped_column(ForeignKey("acss_ticket_triages.id"))
    attribute: Mapped[str] = mapped_column(String(32), nullable=False)
    action: Mapped[str] = mapped_column(String(16), nullable=False)
    original_recommendation: Mapped[str | None] = mapped_column(String(300))
    final_value: Mapped[str | None] = mapped_column(String(300))
    override_reason: Mapped[str | None] = mapped_column(String(1000))
    agent_ref: Mapped[str] = mapped_column(String(128), nullable=False)
    decided_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    ticket: Mapped[Ticket] = relationship(back_populates="decisions")


class TicketEventRecord(TicketBase):
    __tablename__ = "acss_ticket_events"
    __table_args__ = (Index("ix_acss_ticket_events_type_time", "event_type", "occurred_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    ticket_id: Mapped[str] = mapped_column(ForeignKey("acss_tickets.id", ondelete="CASCADE"), nullable=False)
    event_type: Mapped[str] = mapped_column(String(48), nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    metadata_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    ticket: Mapped[Ticket] = relationship(back_populates="events")
