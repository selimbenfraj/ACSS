"""Typed request/response contracts for knowledge and response drafting."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.schemas.tickets import SupportLane


class KnowledgeScope(StrEnum):
    INTERNAL_IT = "INTERNAL_IT"
    EXTERNAL_CUSTOMER = "EXTERNAL_CUSTOMER"
    SHARED_APPROVED = "SHARED_APPROVED"


class KnowledgePublication(StrEnum):
    DRAFT = "DRAFT"
    APPROVED = "APPROVED"
    RETIRED = "RETIRED"


class DocumentMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=300)
    visibility_scope: KnowledgeScope
    language: str | None = Field(default=None, max_length=16, pattern="^[a-z]{2}(-[A-Z]{2})?$")
    document_id: str | None = Field(default=None, max_length=36)
    shared_approval_ref: str | None = Field(default=None, max_length=128)


class KnowledgeMetadataPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = Field(default=None, min_length=1, max_length=300)
    language: str | None = Field(default=None, max_length=16, pattern="^[a-z]{2}(-[A-Z]{2})?$")

    @model_validator(mode="after")
    def require_update(self):
        if self.title is None and self.language is None:
            raise ValueError("at least one metadata field must be supplied")
        return self


class DocumentResponse(BaseModel):
    row_id: str
    document_id: str
    version: int
    title: str
    source_type: str
    filename: str
    lane: str | None
    visibility_scope: str
    language: str | None
    content_fingerprint: str
    ingestion_status: str
    index_status: str
    dense_index_status: str
    publication_status: str
    active: bool
    chunk_count: int
    embedding_model_id: str | None
    indexing_config_version: str
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    page: int
    page_size: int
    total: int


class RetrievalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(min_length=1, max_length=36)
    top_k: int = Field(default=5, ge=1, le=20)


class CitationResponse(BaseModel):
    source_id: str
    document_id: str
    document_title: str
    document_version: int
    chunk_id: str
    page: int | None
    section: str | None
    excerpt: str


class EvidenceResponse(BaseModel):
    chunk_id: str
    document_id: str
    document_version: int
    title: str
    page: int | None
    section: str | None
    excerpt: str
    score: float
    rank: int
    retrieval_method: str


class RetrievalResponse(BaseModel):
    ticket_id: str
    lane: SupportLane
    query_language: str | None
    retrieval_mode: str
    retrieval_config_version: str
    embedding_model: str | None
    evidence: list[EvidenceResponse]
    unavailable_capabilities: list[str]
    latency_ms: float


class DraftResponse(BaseModel):
    id: str
    ticket_id: str
    draft_text: str | None
    citations: list[CitationResponse]
    evidence: list[EvidenceResponse]
    evidence_status: str
    requires_human_review: bool
    escalation_reason: str | None
    suggested_next_steps: list[str]
    status: str
    provenance: dict
    latency_ms: float
    created_at: datetime


class DraftListResponse(BaseModel):
    items: list[DraftResponse]


class DraftReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: str = Field(pattern="^(ACCEPT|EDIT|REJECT)$")
    final_text: str | None = Field(default=None, max_length=20_000)
    reason: str | None = Field(default=None, max_length=1000)
    agent_ref: str = Field(min_length=1, max_length=128)


class DraftReviewResponse(BaseModel):
    id: str
    draft_id: str
    action: str
    original_draft_preserved: bool = True
    final_text: str | None
    reason: str | None
    agent_ref: str
    created_at: datetime
