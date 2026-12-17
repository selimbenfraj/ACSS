"""Dual-lane ticket management, agent review, and partial auto-triage API."""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response

from backend.app.api.dependencies import get_optional_classification_service
from backend.app.api.dependencies_tickets import get_ticket_repository, require_ticket_access
from backend.app.repositories.ticket_repository import (
    InvalidTicketTransition,
    TicketConflict,
    TicketNotFound,
    TicketRepository,
)
from backend.app.schemas.tickets import (
    AgentDecisionResponse,
    AgentReviewRequest,
    SupportLane,
    TicketCreate,
    TicketListResponse,
    TicketPatch,
    TicketResponse,
    TicketStatus,
    TriageResponse,
)
from backend.app.services.classification_service import ClassificationService
from backend.app.services.ticket_triage import TicketInput, TriageOrchestrator


router = APIRouter(dependencies=[Depends(require_ticket_access)])
logger = logging.getLogger(__name__)
Repo = Annotated[TicketRepository, Depends(get_ticket_repository)]


def _ticket(item) -> TicketResponse:
    return TicketResponse(
        id=item.id, lane=item.lane, language_code=item.language_code, requester_ref=item.requester_ref, subject=item.subject,
        description=item.description, status=item.status,
        approved_category=item.approved_category, approved_priority=item.approved_priority,
        assigned_team=item.assigned_team, assigned_agent_ref=item.assigned_agent_ref,
        service_id=item.service_id, service_provenance=item.service_provenance,
        ai_service_suggestion=item.ai_service_suggestion,
        approved_sentiment=item.approved_sentiment, resolution=item.resolution,
        affected_users=item.affected_users, version=item.version,
        created_at=item.created_at, updated_at=item.updated_at,
    )


def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="Ticket was not found")


@router.post("", response_model=TicketResponse, status_code=201)
def create_ticket(
    payload: TicketCreate,
    response: Response,
    repo: Repo,
    idempotency_key: Annotated[str | None, Header(alias="Idempotency-Key", max_length=128)] = None,
) -> TicketResponse:
    try:
        item, created = repo.create(payload.model_dump(mode="json"), idempotency_key=idempotency_key)
    except TicketConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    if not created:
        response.status_code = 200
        response.headers["Idempotency-Replayed"] = "true"
    logger.info("ticket created", extra={"ticket_id": item.id, "lane": item.lane, "created": created})
    return _ticket(item)


@router.get("", response_model=TicketListResponse)
def list_tickets(
    repo: Repo,
    lane: SupportLane | None = None,
    status: TicketStatus | None = None,
    priority: str | None = Query(default=None, pattern="^(LOW|MEDIUM|HIGH|CRITICAL)$"),
    assigned_team: str | None = Query(default=None, max_length=96),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=50, ge=1, le=100),
) -> TicketListResponse:
    items, total = repo.list(lane=lane, status=status, priority=priority, assigned_team=assigned_team, page=page, page_size=page_size)
    return TicketListResponse(items=[_ticket(item) for item in items], page=page, page_size=page_size, total=total)


@router.get("/{ticket_id}", response_model=TicketResponse)
def get_ticket(ticket_id: str, repo: Repo) -> TicketResponse:
    try:
        return _ticket(repo.get(ticket_id))
    except TicketNotFound:
        raise _not_found() from None


@router.patch("/{ticket_id}", response_model=TicketResponse)
def patch_ticket(ticket_id: str, payload: TicketPatch, repo: Repo) -> TicketResponse:
    values = payload.model_dump(exclude={"expected_version"}, mode="json", exclude_unset=True)
    try:
        return _ticket(repo.patch(ticket_id, values, expected_version=payload.expected_version))
    except TicketNotFound:
        raise _not_found() from None
    except TicketConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except InvalidTicketTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None


@router.post("/{ticket_id}/triage", response_model=TriageResponse)
def triage_ticket(
    ticket_id: str,
    repo: Repo,
    classifier: ClassificationService | None = Depends(get_optional_classification_service),
) -> TriageResponse:
    try:
        item = repo.get(ticket_id)
    except TicketNotFound:
        raise _not_found() from None
    # Development's explicit dummy remains visible as unavailable, never a real prediction.
    import os
    configured_lanes = {
        SupportLane(value.strip())
        for value in os.environ.get("ACSS_CATEGORY_MODEL_LANES", "").split(",")
        if value.strip() == SupportLane.EXTERNAL_CUSTOMER.value
    }
    configured_languages = tuple(
        value.strip().casefold()
        for value in os.environ.get("ACSS_CATEGORY_MODEL_LANGUAGES", "").split(",")
        if value.strip()
    )
    orchestrator = TriageOrchestrator(
        classifier=classifier,
        category_supported_lanes=tuple(configured_lanes),
        category_supported_languages=configured_languages,
    )
    recommendation = orchestrator.run(
        TicketInput(lane=SupportLane(item.lane), subject=item.subject, description=item.description, affected_users=item.affected_users, language_code=item.language_code),
        ticket_id=item.id,
    )
    try:
        stored = repo.add_triage(
            ticket_id,
            recommendation.model_dump(mode="json", exclude={"id", "created_at", "duration_ms", "ticket_id"}),
            duration_ms=recommendation.duration_ms,
            requires_manual_review=recommendation.requires_manual_review,
        )
    except TicketNotFound:
        raise _not_found() from None
    result = recommendation.model_copy(update={"id": stored.id, "created_at": stored.created_at})
    logger.info("ticket triage completed", extra={"ticket_id": item.id, "triage_id": stored.id, "manual_review": result.requires_manual_review})
    return result


@router.get("/{ticket_id}/triage", response_model=TriageResponse)
def get_ticket_triage(ticket_id: str, repo: Repo) -> TriageResponse:
    try:
        item = repo.latest_triage(ticket_id)
    except TicketNotFound:
        raise _not_found() from None
    if item is None:
        raise HTTPException(status_code=404, detail="Triage has not been run for this ticket")
    return TriageResponse(id=item.id, ticket_id=item.ticket_id, created_at=item.created_at, duration_ms=item.duration_ms, requires_manual_review=item.requires_manual_review, **item.recommendation)


@router.post("/{ticket_id}/review", response_model=AgentDecisionResponse, status_code=201)
def review_recommendation(ticket_id: str, payload: AgentReviewRequest, repo: Repo) -> AgentDecisionResponse:
    try:
        triage = repo.latest_triage(ticket_id)
        original = None
        if triage is not None:
            recommendation = triage.recommendation.get(payload.attribute)
            if isinstance(recommendation, dict):
                original = recommendation.get("value", recommendation.get("team"))
        decision = repo.add_decision(
            ticket_id, triage_id=triage.id if triage else None, attribute=payload.attribute,
            action=payload.action, original=original, final=payload.final_value,
            reason=payload.override_reason, agent_ref=payload.agent_ref,
        )
    except TicketNotFound:
        raise _not_found() from None
    except TicketConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    logger.info("agent review recorded", extra={"ticket_id": ticket_id, "decision_id": decision.id, "attribute": decision.attribute, "action": decision.action})
    return AgentDecisionResponse.model_validate(decision, from_attributes=True)
