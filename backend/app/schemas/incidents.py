"""Narrow incident API contracts: evidence contains aggregate numbers only."""

from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class IncidentReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_version: int = Field(ge=1)
    decision: str = Field(pattern="^(CONFIRM|INVESTIGATING|MITIGATED|RESOLVED|DISMISS)$")
    actor_ref: str = Field(min_length=1, max_length=128)
    reason: str | None = Field(default=None, max_length=500)


class IncidentTicketSuggestionResponse(BaseModel):
    ticket_id: str
    status: str
    reason_code: str
    version: int


class IncidentResponse(BaseModel):
    id: str
    lane: str
    service_key: str
    service_provenance: str
    status: str
    severity: str
    first_observed_at: datetime
    last_observed_at: datetime
    related_ticket_count: int
    ai_recommendation: dict
    human_decision: list[dict] | None
    version: int
    ticket_ids: list[str]
    ticket_suggestions: list[IncidentTicketSuggestionResponse] = Field(default_factory=list)


class IncidentTicketReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_version: int = Field(ge=1)
    decision: str = Field(pattern="^(CONFIRM|REJECT)$")
    actor_ref: str = Field(min_length=1, max_length=128)


class IncidentListResponse(BaseModel):
    items: list[IncidentResponse]
    total: int


class EventProcessingResponse(BaseModel):
    processed: int
    duplicates: int
    late: int
    invalid: int
    windows_evaluated: int
    incidents_created: int
    alerts_created: int
    windows_materialized: int = 0
    ticket_suggestions_created: int = 0


class IncidentAlertResponse(BaseModel):
    id: str
    incident_id: str
    lane: str
    severity: str
    status: str
    explanation: str
    evidence: dict
    acknowledged_by: str | None
    created_at: datetime


class IncidentKnowledgeResponse(BaseModel):
    incident_id: str
    lane: str
    service_key: str
    retrieval_mode: str
    embedding_model: str | None
    embedding_revision: str | None
    unavailable_capabilities: list[str]
    latency_ms: float
    evidence: list[dict]


class IncidentWorkerStatusResponse(BaseModel):
    availability: str
    status: str
    updated_at: datetime | None
    last_successful_cycle_at: datetime | None
    heartbeat_age_seconds: float | None
    stale_after_seconds: int
    processing_lag_seconds: float | None
    cycle_duration_ms: float | None
    processed_events: int
    consecutive_failures: int
    isolation_forest_state: str
    diagnostic_code: str | None
