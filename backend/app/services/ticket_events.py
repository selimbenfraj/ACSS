"""Stable, content-free event contracts for future RAG and anomaly consumers."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal


TicketEventType = Literal[
    "TicketCreated", "TicketTriaged", "TicketUpdated", "TicketAssigned",
    "TicketResolved", "AgentRecommendationOverridden",
]


@dataclass(frozen=True)
class TicketEvent:
    event_type: TicketEventType
    ticket_id: str
    occurred_at: datetime
    lane: str
    metadata: dict[str, str | int | float | bool | None]
