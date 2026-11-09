from datetime import datetime, timezone, timedelta
import secrets
from sqlalchemy import select
from sqlalchemy.orm import Session
from app.models.ticket import Ticket
from app.models.ticket_event import TicketEvent
from app.services.classification import classify_ticket
from app.services.knowledge import retrieve
from app.services.response_generation import generate_grounded_draft
from app.models.operations import ModelObservation, WorkspaceSetting
from app.config import settings
import json

def draft_response(title: str, description: str, sources: list[dict]) -> str:
    return generate_grounded_draft(title, description, sources)["text"]

def create_ticket(db: Session, payload):
    triage = classify_ticket(f"{payload.title} {payload.description}")
    sources = retrieve(f"{payload.title} {payload.description}", db=db)
    sla_hours={"Critical":settings.sla_critical_hours,"High":settings.sla_high_hours,"Medium":settings.sla_medium_hours,"Low":settings.sla_low_hours}
    first_response_sla_hours={"Critical":settings.sla_first_response_critical_hours,"High":settings.sla_first_response_high_hours,"Medium":settings.sla_first_response_medium_hours,"Low":settings.sla_first_response_low_hours}
    configured=db.get(WorkspaceSetting,"sla_hours")
    if configured:
        try: sla_hours.update(json.loads(configured.value_json))
        except (ValueError,TypeError): pass
    first_configured=db.get(WorkspaceSetting,"first_response_sla_hours")
    if first_configured:
        try: first_response_sla_hours.update(json.loads(first_configured.value_json))
        except (ValueError,TypeError): pass
    ticket = Ticket(
        reference="PENDING", title=payload.title.strip(), description=payload.description.strip(),
        requester_name=payload.requester_name, requester_email=payload.requester_email,
        lane=payload.lane if payload.lane in {"Internal", "External"} else "External",
        category=triage["category"], priority=triage["priority"], sentiment=triage["sentiment"],
        team=triage["team"], ai_confidence=triage["confidence"],
        classification_source=triage["classification_source"], ai_model_version=triage["model_version"],
        ai_draft=(generation := generate_grounded_draft(payload.title, payload.description, sources))["text"],
        ai_generation_source=generation["generation_source"],
        ai_citations_json=json.dumps([{k: source[k] for k in ("source", "chunk", "citation", "source_id", "score")} for source in generation["citations"]]),
        survey_token=secrets.token_urlsafe(32),
        first_response_due_at=datetime.now(timezone.utc) + timedelta(hours=int(first_response_sla_hours.get(triage["priority"],8))),
        sla_due_at=datetime.now(timezone.utc) + timedelta(hours=int(sla_hours.get(triage["priority"],24))),
    )
    db.add(ticket); db.flush()
    db.add(TicketEvent(ticket_id=ticket.id, event_type="ticket_created", actor="requester", detail=f"Ticket created in {ticket.lane} lane"))
    predictions=triage.get("predictions",{})
    if triage["classification_source"] == "trained_multilingual_classifier":
        for task in ("priority","queue","type"):
            pred=predictions.get(task,{})
            if pred.get("label"):
                db.add(ModelObservation(task=task,label=str(pred["label"]),confidence=float(pred.get("confidence",0)),source=triage["classification_source"]))
    ticket.reference = f"SUP-{2500 + ticket.id}"
    db.commit(); db.refresh(ticket)
    return ticket, sources

def list_tickets(db: Session, status: str | None = None, lane: str | None = None, q: str | None = None):
    stmt = select(Ticket).order_by(Ticket.created_at.desc())
    if status and status != "All tickets": stmt = stmt.where(Ticket.status == status)
    if lane: stmt = stmt.where(Ticket.lane == lane)
    if q: stmt = stmt.where((Ticket.title.ilike(f"%{q}%")) | (Ticket.reference.ilike(f"%{q}%")) | (Ticket.requester_name.ilike(f"%{q}%")))
    return list(db.scalars(stmt).all())
