"""Development-gated incident event processing and review routes."""

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import func, select, update

from ai_engine.anomaly_detection.event_processor import process_pending_events
from backend.app.api.dependencies_tickets import get_ticket_repository, require_ticket_access
import os

from backend.app.models.anomaly import AnomalyWorkerHeartbeat, IncidentAlert, IncidentCandidate, IncidentTicketLink, IncidentTicketSuggestion
from backend.app.models.ticket import Ticket
from backend.app.repositories.ticket_repository import TicketRepository
from backend.app.repositories.knowledge_repository import KnowledgeRepository
from backend.app.schemas.incidents import (EventProcessingResponse, IncidentAlertResponse, IncidentKnowledgeResponse,
    IncidentListResponse, IncidentResponse, IncidentReviewRequest, IncidentTicketReviewRequest,
    IncidentTicketSuggestionResponse)
from backend.app.schemas.incidents import IncidentWorkerStatusResponse
from backend.app.schemas.rag import EvidenceResponse

router = APIRouter(dependencies=[Depends(require_ticket_access)])
WORKER_ID = "acss-anomaly-worker-v1"


@router.get("/worker/status", response_model=IncidentWorkerStatusResponse)
def worker_status(repo: TicketRepository = Depends(get_ticket_repository)):
    """Expose aggregate worker health; a stale heartbeat is never reported ready."""
    row = repo.session.get(AnomalyWorkerHeartbeat, WORKER_ID)
    try:
        interval = int(os.environ.get("ACSS_ANOMALY_WORKER_INTERVAL_SECONDS", "15"))
    except ValueError:
        interval = 15
    interval = min(max(interval, 5), 3600)
    stale_after = max(90, interval * 3)
    if row is None:
        return IncidentWorkerStatusResponse(
            availability="NOT_CONFIGURED", status="UNKNOWN", updated_at=None,
            last_successful_cycle_at=None, heartbeat_age_seconds=None,
            stale_after_seconds=stale_after, processing_lag_seconds=None,
            cycle_duration_ms=None, processed_events=0, consecutive_failures=0,
            isolation_forest_state="UNKNOWN", diagnostic_code=None,
        )
    now = datetime.now(timezone.utc)
    updated = row.updated_at
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=timezone.utc)
    age = max(0.0, (now - updated).total_seconds())
    availability = "STALE" if age > stale_after else "FAILED" if row.status == "FAILED" else "AVAILABLE"
    return IncidentWorkerStatusResponse(
        availability=availability, status=row.status, updated_at=row.updated_at,
        last_successful_cycle_at=row.last_successful_cycle_at,
        heartbeat_age_seconds=round(age, 3), stale_after_seconds=stale_after,
        processing_lag_seconds=row.processing_lag_seconds,
        cycle_duration_ms=row.cycle_duration_ms, processed_events=row.processed_events,
        consecutive_failures=row.consecutive_failures,
        isolation_forest_state=row.isolation_forest_state,
        diagnostic_code=row.diagnostic_code,
    )


def response(session, incident):
    ticket_ids = list(session.scalars(select(IncidentTicketLink.ticket_id).join(Ticket, Ticket.id == IncidentTicketLink.ticket_id).where(IncidentTicketLink.incident_id == incident.id, Ticket.lane == incident.lane)))
    suggestions = list(session.scalars(select(IncidentTicketSuggestion).join(Ticket, Ticket.id == IncidentTicketSuggestion.ticket_id).where(IncidentTicketSuggestion.incident_id == incident.id, Ticket.lane == incident.lane)))
    return IncidentResponse(id=incident.id, lane=incident.lane, service_key=incident.service_key, service_provenance=incident.service_provenance, status=incident.status, severity=incident.severity, first_observed_at=incident.first_observed_at, last_observed_at=incident.last_observed_at, related_ticket_count=len(ticket_ids), ai_recommendation=incident.ai_recommendation_json, human_decision=incident.human_decision_json, version=incident.version, ticket_ids=ticket_ids, ticket_suggestions=[IncidentTicketSuggestionResponse(ticket_id=item.ticket_id, status=item.status, reason_code=item.reason_code, version=item.version) for item in suggestions])


@router.post("/process", response_model=EventProcessingResponse)
def process(repo: TicketRepository = Depends(get_ticket_repository)):
    try:
        return EventProcessingResponse(**process_pending_events(repo.session))
    except Exception:
        repo.session.rollback()
        raise HTTPException(503, "Anomaly event processing failed") from None


@router.get("", response_model=IncidentListResponse)
def incidents(lane: str | None = Query(None, pattern="^(INTERNAL_IT|EXTERNAL_CUSTOMER)$"), limit: int = Query(50, ge=1, le=200), repo: TicketRepository = Depends(get_ticket_repository)):
    query = select(IncidentCandidate)
    if lane:
        query = query.where(IncidentCandidate.lane == lane)
    total = int(repo.session.scalar(select(func.count()).select_from(query.subquery())) or 0)
    rows = list(repo.session.scalars(query.order_by(IncidentCandidate.last_observed_at.desc()).limit(limit)))
    return IncidentListResponse(items=[response(repo.session, row) for row in rows], total=total)


@router.patch("/{incident_id}/review", response_model=IncidentResponse)
def review(incident_id: str, payload: IncidentReviewRequest, repo: TicketRepository = Depends(get_ticket_repository)):
    session = repo.session
    row = session.get(IncidentCandidate, incident_id)
    if row is None:
        raise HTTPException(404, "Incident was not found")
    transitions = {"SUSPECTED": {"CONFIRM": "CONFIRMED", "INVESTIGATING": "INVESTIGATING", "DISMISS": "DISMISSED"}, "CONFIRMED": {"INVESTIGATING": "INVESTIGATING", "MITIGATED": "MITIGATED", "RESOLVED": "RESOLVED", "DISMISS": "DISMISSED"}, "INVESTIGATING": {"CONFIRM": "CONFIRMED", "MITIGATED": "MITIGATED", "RESOLVED": "RESOLVED", "DISMISS": "DISMISSED"}, "MITIGATED": {"INVESTIGATING": "INVESTIGATING", "RESOLVED": "RESOLVED"}}
    target = transitions.get(row.status, {}).get(payload.decision)
    if row.version != payload.expected_version or target is None:
        raise HTTPException(409, "Incident changed or transition is not allowed")
    history = list(row.human_decision_json or [])
    history.append({"decision": target, "actor_ref": payload.actor_ref, "reason": payload.reason, "decided_at": datetime.now(timezone.utc).isoformat(), "original_recommendation": row.ai_recommendation_json})
    result = session.execute(update(IncidentCandidate).where(IncidentCandidate.id == row.id, IncidentCandidate.version == payload.expected_version).values(status=target, human_decision_json=history, version=payload.expected_version + 1, updated_at=datetime.now(timezone.utc)))
    if result.rowcount != 1:
        session.rollback()
        raise HTTPException(409, "Incident changed; reload before review")
    session.commit()
    session.refresh(row)
    return response(session, row)


@router.patch("/{incident_id}/tickets/{ticket_id}/review", response_model=IncidentResponse)
def review_ticket_suggestion(incident_id: str, ticket_id: str, payload: IncidentTicketReviewRequest,
                             repo: TicketRepository = Depends(get_ticket_repository)):
    session = repo.session
    incident = session.get(IncidentCandidate, incident_id)
    ticket = session.get(Ticket, ticket_id)
    suggestion = session.scalar(select(IncidentTicketSuggestion).where(
        IncidentTicketSuggestion.incident_id == incident_id,
        IncidentTicketSuggestion.ticket_id == ticket_id,
    ))
    if incident is None or ticket is None or suggestion is None or incident.lane != ticket.lane or suggestion.lane != ticket.lane:
        raise HTTPException(404, "Incident ticket suggestion was not found")
    if suggestion.version != payload.expected_version or suggestion.status != "SUGGESTED":
        raise HTTPException(409, "Ticket suggestion changed; reload before review")
    if payload.decision == "CONFIRM" and ticket.service_provenance in {"HUMAN_CONFIRMED", "TRUSTED_SOURCE"} and ticket.service_id != incident.service_key:
        raise HTTPException(409, "Confirmed ticket service is incompatible with this incident")
    status = "CONFIRMED" if payload.decision == "CONFIRM" else "REJECTED"
    result = session.execute(update(IncidentTicketSuggestion).where(
        IncidentTicketSuggestion.id == suggestion.id,
        IncidentTicketSuggestion.version == payload.expected_version,
        IncidentTicketSuggestion.status == "SUGGESTED",
    ).values(status=status, reviewed_by=payload.actor_ref, reviewed_at=datetime.now(timezone.utc), version=payload.expected_version + 1))
    if result.rowcount != 1:
        session.rollback()
        raise HTTPException(409, "Ticket suggestion changed; reload before review")
    if status == "CONFIRMED":
        link = session.scalar(select(IncidentTicketLink).where(IncidentTicketLink.incident_id == incident_id, IncidentTicketLink.ticket_id == ticket_id))
        if link is None:
            session.add(IncidentTicketLink(incident_id=incident_id, ticket_id=ticket_id))
            incident.related_ticket_count += 1
            incident.version += 1
    session.commit()
    session.refresh(incident)
    return response(session, incident)


@router.get("/alerts", response_model=list[IncidentAlertResponse])
def alerts(lane: str | None = Query(None, pattern="^(INTERNAL_IT|EXTERNAL_CUSTOMER)$"), limit: int = Query(50, ge=1, le=200), repo: TicketRepository = Depends(get_ticket_repository)):
    query = select(IncidentAlert)
    if lane:
        query = query.where(IncidentAlert.lane == lane)
    return [IncidentAlertResponse(id=x.id, incident_id=x.incident_id, lane=x.lane, severity=x.severity, status=x.status, explanation=x.explanation, evidence=x.evidence_json, acknowledged_by=x.acknowledged_by, created_at=x.created_at) for x in repo.session.scalars(query.order_by(IncidentAlert.created_at.desc()).limit(limit))]


@router.post("/alerts/{alert_id}/acknowledge", response_model=IncidentAlertResponse)
def acknowledge(alert_id: str, actor_ref: str = Query(min_length=1, max_length=128), repo: TicketRepository = Depends(get_ticket_repository)):
    session = repo.session
    row = session.get(IncidentAlert, alert_id)
    if row is None:
        raise HTTPException(404, "Alert was not found")
    if row.status == "OPEN":
        now = datetime.now(timezone.utc)
        session.execute(update(IncidentAlert).where(IncidentAlert.id == alert_id, IncidentAlert.status == "OPEN").values(status="ACKNOWLEDGED", acknowledged_by=actor_ref, acknowledged_at=now, updated_at=now))
        session.commit()
        session.refresh(row)
    return IncidentAlertResponse(id=row.id, incident_id=row.incident_id, lane=row.lane, severity=row.severity, status=row.status, explanation=row.explanation, evidence=row.evidence_json, acknowledged_by=row.acknowledged_by, created_at=row.created_at)


@router.post("/{incident_id}/knowledge/retrieve", response_model=IncidentKnowledgeResponse)
def retrieve_incident_knowledge(incident_id: str, request: Request, top_k: int = Query(5, ge=1, le=10),
                                repo: TicketRepository = Depends(get_ticket_repository)):
    """Retrieve only published knowledge allowed for the incident lane; generation is not invoked."""
    incident = repo.session.get(IncidentCandidate, incident_id)
    if incident is None:
        raise HTTPException(404, "Incident was not found")
    service = getattr(request.app.state, "rag_service", None)
    if service is None:
        from backend.app.services.rag_service import RagService
        service = RagService()
        request.app.state.rag_service = service
    linked_tickets = list(repo.session.scalars(
        select(Ticket).join(IncidentTicketLink, IncidentTicketLink.ticket_id == Ticket.id)
        .where(IncidentTicketLink.incident_id == incident.id, Ticket.lane == incident.lane)
        .order_by(IncidentTicketLink.linked_at.desc()).limit(5)
    ))
    safe_summary = f"Incident service {incident.service_key}; state {incident.status}; severity {incident.severity}."
    aggregate = incident.ai_recommendation_json.get("evidence", {}) if isinstance(incident.ai_recommendation_json, dict) else {}
    bounded_evidence = " ".join(f"{str(key)[:32]} {str(value)[:64]}" for key, value in list(aggregate.items())[:8])
    confirmed_context = " ".join(f"{ticket.subject[:160]} {ticket.description[:320]}" for ticket in linked_tickets)
    query_ticket = type("IncidentRetrievalQuery", (), {
        "lane": incident.lane, "language_code": None, "subject": safe_summary,
        "description": f"{bounded_evidence} {confirmed_context}"[:2000],
        "approved_category": None, "approved_priority": None, "assigned_team": incident.service_key,
    })()
    try:
        result = service.retrieve(ticket=query_ticket, repository=KnowledgeRepository(repo.session), top_k=top_k)
    except Exception:
        raise HTTPException(503, "Incident knowledge retrieval is unavailable") from None
    return IncidentKnowledgeResponse(
        incident_id=incident.id, lane=incident.lane, service_key=incident.service_key,
        retrieval_mode=result.mode, embedding_model=getattr(service.embedder, "model_id", None) if result.mode == "hybrid_rrf" else None,
        embedding_revision=getattr(service.embedder, "revision", None) if result.mode == "hybrid_rrf" else None,
        unavailable_capabilities=result.unavailable, latency_ms=result.latency_ms,
        evidence=[EvidenceResponse(chunk_id=hit.chunk_id, document_id=hit.document_id,
            document_version=hit.document_version, title=hit.title, page=hit.page, section=hit.section,
            excerpt=hit.text, score=hit.score, rank=hit.rank, retrieval_method=hit.retrieval_method).model_dump(mode="json")
            for hit in result.hits],
    )
