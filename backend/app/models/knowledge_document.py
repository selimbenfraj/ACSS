"""Versioned knowledge documents and chunk payloads in the application DB."""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.database.session import TicketBase


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class KnowledgeDocument(TicketBase):
    __tablename__ = "acss_knowledge_documents"
    __table_args__ = (
        UniqueConstraint("document_id", "version", name="uq_acss_knowledge_document_version"),
        Index("ix_acss_knowledge_documents_scope", "publication_status", "active", "visibility_scope", "lane"),
        Index("ix_acss_knowledge_documents_fingerprint", "content_fingerprint"),
    )

    row_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    document_id: Mapped[str] = mapped_column(String(36), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    source_type: Mapped[str] = mapped_column(String(24), nullable=False)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    source_ref: Mapped[str | None] = mapped_column(String(512))
    lane: Mapped[str | None] = mapped_column(String(32))
    visibility_scope: Mapped[str] = mapped_column(String(32), nullable=False)
    language: Mapped[str | None] = mapped_column(String(16))
    content_fingerprint: Mapped[str] = mapped_column(String(64), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    extracted_sections: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    ingestion_status: Mapped[str] = mapped_column(String(24), nullable=False, default="PENDING")
    index_status: Mapped[str] = mapped_column(String(24), nullable=False, default="NOT_INDEXED")
    dense_index_status: Mapped[str] = mapped_column(String(24), nullable=False, default="UNAVAILABLE")
    publication_status: Mapped[str] = mapped_column(String(24), nullable=False, default="DRAFT")
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    embedding_model_id: Mapped[str | None] = mapped_column(String(256))
    indexing_config_version: Mapped[str] = mapped_column(String(64), nullable=False, default="acss-bm25-v1")
    shared_approval_ref: Mapped[str | None] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now, onupdate=_utc_now)
    chunks: Mapped[list["KnowledgeChunk"]] = relationship(back_populates="document", cascade="all, delete-orphan")


class KnowledgeChunk(TicketBase):
    __tablename__ = "acss_knowledge_chunks"
    __table_args__ = (
        Index("ix_acss_knowledge_chunks_doc", "document_row_id", "ordinal"),
        Index("ix_acss_knowledge_chunks_scope", "lane", "visibility_scope", "publication_status", "active"),
    )

    chunk_id: Mapped[str] = mapped_column(String(72), primary_key=True)
    document_row_id: Mapped[str] = mapped_column(ForeignKey("acss_knowledge_documents.row_id", ondelete="CASCADE"), nullable=False)
    document_id: Mapped[str] = mapped_column(String(36), nullable=False)
    document_version: Mapped[int] = mapped_column(Integer, nullable=False)
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    page: Mapped[int | None] = mapped_column(Integer)
    section: Mapped[str | None] = mapped_column(String(512))
    lane: Mapped[str | None] = mapped_column(String(32))
    visibility_scope: Mapped[str] = mapped_column(String(32), nullable=False)
    language: Mapped[str | None] = mapped_column(String(16))
    title: Mapped[str] = mapped_column(String(300), nullable=False)
    publication_status: Mapped[str] = mapped_column(String(24), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False)
    embedding_model_id: Mapped[str | None] = mapped_column(String(256))
    chunking_config_version: Mapped[str] = mapped_column(String(64), nullable=False)
    document: Mapped[KnowledgeDocument] = relationship(back_populates="chunks")


class RAGDraft(TicketBase):
    __tablename__ = "acss_rag_drafts"
    __table_args__ = (Index("ix_acss_rag_drafts_ticket_created", "ticket_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    ticket_id: Mapped[str] = mapped_column(ForeignKey("acss_tickets.id", ondelete="CASCADE"), nullable=False)
    draft_text: Mapped[str | None] = mapped_column(Text)
    evidence_status: Mapped[str] = mapped_column(String(32), nullable=False)
    citations: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    retrieved_chunk_ids: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    retrieved_evidence: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    provenance: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    escalation_reason: Mapped[str | None] = mapped_column(String(1000))
    suggested_next_steps: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    requires_human_review: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="DRAFT")
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)


class RAGReview(TicketBase):
    __tablename__ = "acss_rag_reviews"
    __table_args__ = (Index("ix_acss_rag_reviews_draft_created", "draft_id", "created_at"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    draft_id: Mapped[str] = mapped_column(ForeignKey("acss_rag_drafts.id", ondelete="CASCADE"), nullable=False)
    action: Mapped[str] = mapped_column(String(16), nullable=False)
    final_text: Mapped[str | None] = mapped_column(Text)
    reason: Mapped[str | None] = mapped_column(String(1000))
    agent_ref: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=_utc_now)
