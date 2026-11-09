from datetime import datetime, timezone
from sqlalchemy import DateTime, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column
from app.database.session import Base

class Ticket(Base):
    __tablename__ = "tickets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    reference: Mapped[str] = mapped_column(String(24), unique=True, index=True)
    title: Mapped[str] = mapped_column(String(240), index=True)
    description: Mapped[str] = mapped_column(Text)
    requester_name: Mapped[str] = mapped_column(String(160), default="New requester")
    requester_email: Mapped[str] = mapped_column(String(240), default="")
    lane: Mapped[str] = mapped_column(String(20), default="External")
    category: Mapped[str] = mapped_column(String(80), default="General inquiry")
    priority: Mapped[str] = mapped_column(String(20), default="Medium")
    status: Mapped[str] = mapped_column(String(30), default="Open")
    sentiment: Mapped[str] = mapped_column(String(20), default="Neutral")
    team: Mapped[str] = mapped_column(String(100), default="Support")
    assignee: Mapped[str] = mapped_column(String(160), default="Unassigned")
    ai_draft: Mapped[str] = mapped_column(Text, default="")
    ai_confidence: Mapped[float] = mapped_column(default=0.0)
    classification_source: Mapped[str] = mapped_column(String(60), default="rules_fallback")
    ai_model_version: Mapped[str] = mapped_column(String(80), default="none")
    ai_generation_source: Mapped[str] = mapped_column(String(80), default="human_review_required")
    ai_citations_json: Mapped[str] = mapped_column(Text, default="[]")
    feedback: Mapped[str] = mapped_column(String(20), default="Pending")
    first_response_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    first_response_due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    sla_due_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    survey_token: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))
