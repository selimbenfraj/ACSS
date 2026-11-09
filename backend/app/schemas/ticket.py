from datetime import datetime
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class TicketCreate(BaseModel):
    title: str = Field(min_length=3, max_length=240)
    description: str = Field(min_length=5, max_length=20000)
    requester_name: str = Field(default="New requester", max_length=160)
    requester_email: str = Field(default="", max_length=240)
    lane: Literal["Internal", "External"] = "External"

class TicketUpdate(BaseModel):
    status: Literal["Open", "In progress", "Pending", "Resolved"] | None = None
    assignee: str | None = Field(default=None, max_length=160)
    team: str | None = Field(default=None, max_length=100)
    priority: Literal["Critical", "High", "Medium", "Low"] | None = None

class TicketFeedbackCreate(BaseModel):
    action: Literal["approved", "edited", "rejected"]
    response_text: str = Field(default="", max_length=20000)
    reviewer: str = Field(default="Demo reviewer", max_length=160)

class TicketOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    reference: str
    title: str
    description: str
    requester_name: str
    requester_email: str
    lane: str
    category: str
    priority: str
    status: str
    sentiment: str
    team: str
    assignee: str
    ai_draft: str
    ai_confidence: float
    classification_source: str = "rules_fallback"
    ai_model_version: str = "none"
    ai_generation_source: str = "human_review_required"
    ai_citations_json: str = "[]"
    feedback: str
    first_response_at: datetime | None = None
    resolved_at: datetime | None = None
    first_response_due_at: datetime | None = None
    sla_due_at: datetime | None = None
    survey_token: str = ""
    created_at: datetime
    updated_at: datetime
