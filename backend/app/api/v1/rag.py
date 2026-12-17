"""Ticket-scoped retrieval, grounded draft and agent review endpoints."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request

from backend.app.api.dependencies_tickets import get_ticket_repository, require_ticket_access
from backend.app.monitoring.rag_metrics import rag_metrics
from backend.app.repositories.knowledge_repository import KnowledgeConflict, KnowledgeNotFound, KnowledgeRepository
from backend.app.repositories.ticket_repository import TicketNotFound, TicketRepository
from backend.app.schemas.rag import (
    CitationResponse,
    DraftListResponse,
    DraftResponse,
    DraftReviewRequest,
    DraftReviewResponse,
    RetrievalRequest,
    RetrievalResponse,
)
from backend.app.services.rag_service import RagService, RETRIEVAL_CONFIG_VERSION


router = APIRouter(dependencies=[Depends(require_ticket_access)])
logger = logging.getLogger(__name__)
Repo = Annotated[TicketRepository, Depends(get_ticket_repository)]


def _service(request) -> RagService:
    service = getattr(request.app.state, "rag_service", None)
    if service is None:
        service = RagService()
        request.app.state.rag_service = service
    return service


def _draft_response(draft) -> DraftResponse:
    citations = [CitationResponse(**item) for item in draft.citations]
    from backend.app.schemas.rag import EvidenceResponse
    evidence = [EvidenceResponse(**item) for item in draft.retrieved_evidence]
    return DraftResponse(
        id=draft.id, ticket_id=draft.ticket_id, draft_text=draft.draft_text,
        citations=citations, evidence=evidence, evidence_status=draft.evidence_status,
        requires_human_review=draft.requires_human_review,
        escalation_reason=draft.escalation_reason,
        suggested_next_steps=draft.suggested_next_steps, status=draft.status, provenance=draft.provenance,
        latency_ms=draft.latency_ms, created_at=draft.created_at,
    )


def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="Ticket or RAG resource was not found")


@router.post("/rag/retrieve", response_model=RetrievalResponse)
def retrieve(payload: RetrievalRequest, request: Request, repo: Repo) -> RetrievalResponse:
    try:
        ticket = repo.get(payload.ticket_id)
        service = _service(request)
        result = service.retrieve(ticket=ticket, repository=KnowledgeRepository(repo.session), top_k=payload.top_k)
        return RetrievalResponse(
            ticket_id=ticket.id, lane=ticket.lane, query_language=result.language,
            retrieval_mode=result.mode, retrieval_config_version=RETRIEVAL_CONFIG_VERSION,
            embedding_model=getattr(service.embedder, "model_id", None) if result.mode == "hybrid_rrf" else None,
            evidence=[{
                "chunk_id": item.chunk_id, "document_id": item.document_id,
                "document_version": item.document_version, "title": item.title,
                "page": item.page, "section": item.section, "excerpt": item.text,
                "score": item.score, "rank": item.rank,
                "retrieval_method": item.retrieval_method,
            } for item in result.hits],
            unavailable_capabilities=result.unavailable, latency_ms=result.latency_ms,
        )
    except TicketNotFound:
        raise _not_found() from None


@router.post("/tickets/{ticket_id}/drafts", response_model=DraftResponse, status_code=201)
def create_draft(ticket_id: str, request: Request, repo: Repo) -> DraftResponse:
    try:
        ticket = repo.get(ticket_id)
        result = _service(request).draft(ticket=ticket, repository=KnowledgeRepository(repo.session))
        return _draft_response(result.draft)
    except TicketNotFound:
        raise _not_found() from None
    except Exception as exc:
        logger.warning("RAG draft request failed", extra={"error_type": type(exc).__name__})
        raise HTTPException(status_code=503, detail="RAG draft generation is unavailable") from None


@router.get("/tickets/{ticket_id}/drafts", response_model=DraftListResponse)
def list_drafts(ticket_id: str, repo: Repo) -> DraftListResponse:
    try:
        rows = KnowledgeRepository(repo.session).list_drafts(ticket_id)
        return DraftListResponse(items=[_draft_response(item) for item in rows])
    except KnowledgeNotFound:
        raise _not_found() from None


@router.post("/tickets/{ticket_id}/drafts/{draft_id}/review", response_model=DraftReviewResponse, status_code=201)
def review_draft(ticket_id: str, draft_id: str, payload: DraftReviewRequest, repo: Repo) -> DraftReviewResponse:
    try:
        item = KnowledgeRepository(repo.session).review_draft(
            ticket_id, draft_id, action=payload.action,
            final_text=payload.final_text, reason=payload.reason, agent_ref=payload.agent_ref,
        )
        event = {"ACCEPT": "draft_acceptance", "EDIT": "draft_edit", "REJECT": "draft_rejection"}[item.action]
        rag_metrics.record(event)
        return DraftReviewResponse(
            id=item.id, draft_id=item.draft_id, action=item.action,
            final_text=item.final_text, reason=item.reason,
            agent_ref=item.agent_ref, created_at=item.created_at,
        )
    except KnowledgeNotFound:
        raise _not_found() from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None
    except KnowledgeConflict:
        raise HTTPException(status_code=409, detail="RAG draft already has a final decision") from None
