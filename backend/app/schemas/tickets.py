"""Stable HTTP schemas for dual-lane ticket management and triage."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pydantic import BaseModel, ConfigDict, Field


class SupportLane(StrEnum):
    INTERNAL_IT = "INTERNAL_IT"
    EXTERNAL_CUSTOMER = "EXTERNAL_CUSTOMER"


class TicketStatus(StrEnum):
    OPEN = "OPEN"
    TRIAGED = "TRIAGED"
    IN_PROGRESS = "IN_PROGRESS"
    WAITING_FOR_REQUESTER = "WAITING_FOR_REQUESTER"
    RESOLVED = "RESOLVED"
    CLOSED = "CLOSED"


class CapabilityStatus(StrEnum):
    SUCCESS = "SUCCESS"
    UNCERTAIN = "UNCERTAIN"
    UNSUPPORTED = "UNSUPPORTED"
    UNAVAILABLE = "UNAVAILABLE"
    FAILED = "FAILED"


class TicketCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    lane: SupportLane
    language_code: str | None = Field(default=None, pattern="^[a-z]{2}(-[A-Z]{2})?$", max_length=16)
    subject: str = Field(min_length=1, max_length=300)
    description: str = Field(min_length=1, max_length=20_000)
    requester_ref: str | None = Field(default=None, max_length=128)
    affected_users: int | None = Field(default=None, ge=1, le=1_000_000)


class TicketPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: TicketStatus | None = None
    assigned_team: str | None = Field(default=None, max_length=96)
    assigned_agent_ref: str | None = Field(default=None, max_length=128)
    expected_version: int = Field(ge=1)


class TicketResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    lane: SupportLane
    language_code: str | None
    requester_ref: str | None
    subject: str
    description: str
    status: TicketStatus
    approved_category: str | None
    approved_priority: str | None
    assigned_team: str | None
    service_id: str | None
    service_provenance: str
    ai_service_suggestion: str | None
    assigned_agent_ref: str | None
    approved_sentiment: str | None
    resolution: str | None
    affected_users: int | None
    version: int
    created_at: datetime
    updated_at: datetime


class CategoryRecommendation(BaseModel):
    status: CapabilityStatus
    value: str | None = None
    confidence: float | None = None
    provider: str | None = None
    provider_version: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    source_run_id: str | None = None
    dataset_provenance: str | None = None
    dataset_version: str | None = None
    anonymizer_version: str | None = None
    confidence_method: str | None = None
    confidence_calibrated: bool | None = None
    release_status: str | None = None
    reason: str


class PriorityRecommendation(BaseModel):
    status: CapabilityStatus
    value: str | None = None
    policy_name: str
    policy_version: str
    policy_fingerprint: str
    evidence: list[str] = Field(default_factory=list)
    reason: str


class RoutingRecommendation(BaseModel):
    status: CapabilityStatus
    team: str | None = None
    policy_name: str
    policy_version: str
    policy_fingerprint: str
    reason: str
    manual_review: bool


class SentimentRecommendation(BaseModel):
    status: CapabilityStatus
    value: str = "UNKNOWN"
    confidence: float | None = None
    provider: str | None = None
    provider_version: str | None = None
    supported_languages: list[str] = Field(default_factory=list)
    reason: str


class TriageResponse(BaseModel):
    id: str
    ticket_id: str
    created_at: datetime
    duration_ms: float
    requires_manual_review: bool
    category: CategoryRecommendation
    priority: PriorityRecommendation
    routing: RoutingRecommendation
    sentiment: SentimentRecommendation


class AgentReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attribute: str = Field(pattern="^(category|priority|assigned_team|sentiment|service_id)$")
    action: str = Field(pattern="^(ACCEPT|OVERRIDE|REJECT)$")
    final_value: str | None = Field(default=None, max_length=300)
    override_reason: str | None = Field(default=None, max_length=1000)
    agent_ref: str = Field(min_length=1, max_length=128)


class AgentDecisionResponse(BaseModel):
    id: str
    ticket_id: str
    triage_id: str | None
    attribute: str
    action: str
    original_recommendation: str | None
    final_value: str | None
    override_reason: str | None
    agent_ref: str
    decided_at: datetime


class TicketListResponse(BaseModel):
    items: list[TicketResponse]
    page: int
    page_size: int
    total: int


class TicketMetricsResponse(BaseModel):
    ticket_count_by_lane: dict[str, int]
    ticket_count_by_status: dict[str, int]
    triage_count: int
    manual_review_count: int
    agent_decision_count: int
    agent_override_count: int
    agent_override_rate: float
    triage_average_latency_ms: float | None
    category_recommendations: dict[str, int]
    priority_recommendations: dict[str, int]
    routing_recommendations: dict[str, int]
    sentiment_recommendations: dict[str, int]
    capability_status_counts: dict[str, int]
