from fastapi import APIRouter, Depends, HTTPException, Query, UploadFile, File
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from app.database.session import get_db
from app.models.ticket import Ticket
from app.models.feedback import TicketFeedback
from app.models.ticket_event import TicketEvent
from app.schemas.ticket import TicketCreate, TicketOut, TicketUpdate, TicketFeedbackCreate
from app.schemas.ai import ClassificationRequest, TicketClassificationResponse
from app.services.ticket_service import create_ticket, list_tickets
from app.services.knowledge import documents, retrieve, knowledge_summary, index_documents
from app.services.classification import classify_ticket
from app.services.anomaly_detection import detect_ticket_anomalies
from app.core.security import require_roles
from app.models.user import User
from app.config import settings
from app.models.operations import CustomerSurvey, WorkspaceSetting, NotificationLog, ModelObservation
from app.services.notification_service import send_email, send_chat_webhook
from datetime import datetime, timedelta, timezone
import secrets
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError, HTTPError
import json
import os

router = APIRouter(prefix="/api/v1")


def _customer_safe_ticket(ticket: Ticket, user: User | None):
    if user and user.role == "Customer":
        safe = TicketOut.model_validate(ticket)
        safe.ai_draft = ""
        safe.ai_confidence = 0.0
        safe.classification_source = "hidden"
        safe.ai_model_version = "none"
        safe.ai_generation_source = "hidden_for_customer"
        safe.ai_citations_json = "[]"
        return safe
    return ticket

@router.get("/health")
def health(): return {"status": "ok", "service": "acss-api"}

@router.post("/ai/classify", response_model=TicketClassificationResponse)
def classify_ticket_endpoint(payload: ClassificationRequest, user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent"))):
    result = classify_ticket(payload.text.strip())
    result["confidence_semantics"] = "maximum class probability minimum across priority, type and queue; not a calibrated probability" if result["classification_source"] == "trained_multilingual_classifier" else "rule-match heuristic; not a probability"
    return result

@router.get("/tickets", response_model=list[TicketOut])
def get_tickets(status: str | None = None, lane: str | None = None, q: str | None = None, db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent", "Customer"))):
    rows = list_tickets(db, status, lane, q)
    if user and user.role == "Customer":
        rows = [row for row in rows if row.lane == "External" and row.requester_email == user.email]
    return [_customer_safe_ticket(row, user) for row in rows]

@router.post("/tickets", response_model=TicketOut, status_code=201)
def post_ticket(payload: TicketCreate, db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent", "Customer"))):
    if user and user.role == "Customer":
        payload.lane = "External"
        payload.requester_email = user.email
        payload.requester_name = user.full_name
    ticket, _ = create_ticket(db, payload)
    if settings.chat_webhook_url:
        channel_setting=db.get(WorkspaceSetting,"notifications")
        channel_enabled=True
        if channel_setting:
            try: channel_enabled=json.loads(channel_setting.value_json).get("chat_webhook_enabled",True)
            except (ValueError,TypeError): pass
        if channel_enabled: send_chat_webhook(db, f"New ACSS ticket {ticket.reference}: {ticket.title} · {ticket.priority} · {ticket.lane}", ticket.id)
    return _customer_safe_ticket(ticket, user)

@router.get("/tickets/{reference}", response_model=TicketOut)
def get_ticket(reference: str, db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent", "Customer"))):
    ticket = db.scalar(select(Ticket).where(Ticket.reference == reference))
    if not ticket or (user and user.role == "Customer" and (ticket.lane != "External" or ticket.requester_email != user.email)): raise HTTPException(404, "Ticket not found")
    return _customer_safe_ticket(ticket, user)

@router.patch("/tickets/{reference}", response_model=TicketOut)
def patch_ticket(reference: str, payload: TicketUpdate, db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent"))):
    ticket = db.scalar(select(Ticket).where(Ticket.reference == reference))
    if not ticket: raise HTTPException(404, "Ticket not found")
    changes = payload.model_dump(exclude_unset=True)
    changed = []
    previous_status = ticket.status
    for key, value in changes.items():
        if value is not None and getattr(ticket, key) != value:
            changed.append(f"{key}: {getattr(ticket, key)} -> {value}")
            setattr(ticket, key, value)
    now = datetime.now(timezone.utc)
    if ticket.status == "Resolved" and previous_status != "Resolved":
        ticket.resolved_at = now
    elif previous_status == "Resolved" and ticket.status != "Resolved":
        ticket.resolved_at = None
    if changed:
        db.add(TicketEvent(ticket_id=ticket.id, event_type="ticket_updated", actor=user.email if user else "workspace_user", detail="; ".join(changed)))
    db.commit(); db.refresh(ticket)
    return ticket

@router.post("/tickets/{reference}/feedback", response_model=TicketOut)
def ticket_feedback(reference: str, payload: TicketFeedbackCreate, db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent"))):
    ticket = db.scalar(select(Ticket).where(Ticket.reference == reference))
    if not ticket: raise HTTPException(404, "Ticket not found")
    action = payload.action.lower()
    if action not in {"approved", "edited", "rejected"}: raise HTTPException(422, "Action must be approved, edited, or rejected")
    reviewer = user.email if user else payload.reviewer
    db.add(TicketFeedback(ticket_id=ticket.id, action=action, response_text=payload.response_text, reviewer=reviewer))
    db.add(TicketEvent(ticket_id=ticket.id, event_type=f"draft_{action}", actor=reviewer, detail="Human review feedback recorded"))
    ticket.feedback = action.title()
    if action == "edited": ticket.ai_draft = payload.response_text
    db.commit(); db.refresh(ticket)
    return ticket

@router.get("/analytics/summary")
def analytics_summary(db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager"))):
    total = db.scalar(select(func.count(Ticket.id))) or 0
    event_total = db.scalar(select(func.count(TicketEvent.id))) or 0
    rows = db.execute(select(Ticket.status, func.count(Ticket.id)).group_by(Ticket.status)).all()
    priorities = db.execute(select(Ticket.priority, func.count(Ticket.id)).group_by(Ticket.priority)).all()
    lanes = db.execute(select(Ticket.lane, func.count(Ticket.id)).group_by(Ticket.lane)).all()
    return {"total_tickets": total, "total_events": event_total, "by_status": dict(rows), "by_priority": dict(priorities), "by_lane": dict(lanes)}

@router.get("/knowledge")
def list_knowledge(user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent"))):
    return [{"name": d["name"], "characters": len(d["content"])} for d in documents()]

@router.get("/knowledge/summary")
def get_knowledge_summary(db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent"))):
    return knowledge_summary(db)

@router.post("/knowledge/search")
def search_knowledge(payload: dict, db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent"))):
    query = str(payload.get("query", "")).strip()
    if not query: raise HTTPException(422, "query is required")
    results = retrieve(query, db=db)
    return {"retrieval_mode": results[0].get("retrieval_mode", "sparse_tfidf_fallback") if results else knowledge_summary(db).get("retrieval_mode"), "results": results}

@router.get("/feedback/summary")
def feedback_summary(db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager"))):
    rows = db.execute(select(TicketFeedback.action, func.count(TicketFeedback.id)).group_by(TicketFeedback.action)).all()
    return dict(rows)


@router.get("/tickets/{reference}/events")
def get_ticket_events(reference: str, db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent", "Customer"))):
    ticket = db.scalar(select(Ticket).where(Ticket.reference == reference))
    if not ticket or (user and user.role == "Customer" and (ticket.lane != "External" or ticket.requester_email != user.email)):
        raise HTTPException(404, "Ticket not found")
    rows = db.scalars(select(TicketEvent).where(TicketEvent.ticket_id == ticket.id).order_by(TicketEvent.created_at.asc())).all()
    return [{"id": e.id, "event_type": e.event_type, "actor": e.actor, "detail": e.detail, "created_at": e.created_at} for e in rows]


@router.get("/incidents/anomalies")
def incident_anomalies(db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager"))):
    return detect_ticket_anomalies(db)


@router.get("/activity/recent")
def recent_activity(limit: int = Query(default=12, ge=1, le=50), db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent"))):
    rows = db.execute(
        select(TicketEvent, Ticket.reference, Ticket.title)
        .join(Ticket, Ticket.id == TicketEvent.ticket_id)
        .order_by(TicketEvent.created_at.desc())
        .limit(limit)
    ).all()
    return [{
        "id": event.id, "reference": reference, "ticket_title": title,
        "event_type": event.event_type, "actor": event.actor,
        "detail": event.detail, "created_at": event.created_at,
    } for event, reference, title in rows]


@router.post("/knowledge/upload", status_code=201)
async def upload_knowledge(file: UploadFile = File(...), user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent"))):
    original = Path(file.filename or "").name
    suffix = Path(original).suffix.lower()
    if suffix not in {".md", ".txt"}:
        raise HTTPException(415, "Only Markdown (.md) and text (.txt) files are supported")
    content = await file.read(1_000_001)
    if len(content) > 1_000_000:
        raise HTTPException(413, "Knowledge documents are limited to 1 MB")
    try:
        decoded = content.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(422, "Document must be UTF-8 encoded text")
    if not decoded.strip():
        raise HTTPException(422, "Document is empty")
    safe_stem = "".join(char for char in Path(original).stem if char.isalnum() or char in "-_ ").strip().replace(" ", "-")[:80] or "knowledge-document"
    root = Path(settings.knowledge_dir)
    if not root.is_absolute():
        root = Path(__file__).resolve().parents[2] / root
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{safe_stem}{suffix}"
    version = 2
    while target.exists():
        target = root / f"{safe_stem}-{version}{suffix}"
        version += 1
    target.write_text(decoded, encoding="utf-8")
    return {"name": target.name, "characters": len(decoded), "status": "indexed_on_next_search"}


@router.post("/tickets/{reference}/send-response")
def send_ticket_response(reference: str, channel: str = Query(default="email", pattern="^(email|chat)$"), db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager", "Support Agent"))):
    ticket = db.scalar(select(Ticket).where(Ticket.reference == reference))
    if not ticket: raise HTTPException(404, "Ticket not found")
    if ticket.feedback != "Approved": raise HTTPException(409, "A human reviewer must approve the draft before it can be sent")
    notification_setting=db.get(WorkspaceSetting,"notifications")
    if notification_setting:
        try:
            channel_key="email_enabled" if channel=="email" else "chat_webhook_enabled"
            if not json.loads(notification_setting.value_json).get(channel_key,True): raise HTTPException(409,f"{channel.title()} delivery is disabled in workspace settings")
        except (ValueError,TypeError): pass
    message=ticket.ai_draft
    if channel == "chat":
        result=send_chat_webhook(db,f"Approved support reply for {ticket.reference} ({ticket.requester_name}):\n{message}",ticket.id)
        event_detail="Approved response posted to configured internal team chat webhook"
    else:
        if not ticket.requester_email: raise HTTPException(422, "Ticket has no requester email address")
        if ticket.status == "Resolved" and ticket.survey_token:
            message += f"\n\nPlease rate your support experience: {settings.public_app_url.rstrip('/')}/survey/{ticket.survey_token}"
        result=send_email(db,ticket.requester_email,f"ACSS support response · {ticket.reference}",message,ticket.id)
        event_detail="Approved response delivered by email"
    if result["sent"]:
        if ticket.first_response_at is None and channel == "email": ticket.first_response_at = datetime.now(timezone.utc)
        db.add(TicketEvent(ticket_id=ticket.id,event_type="response_sent",actor=user.email if user else "workspace_user",detail=event_detail))
        db.commit()
    return result

@router.get("/notifications/recent")
def recent_notifications(limit: int = Query(default=20, ge=1, le=100), db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager"))):
    rows=db.scalars(select(NotificationLog).order_by(NotificationLog.created_at.desc()).limit(limit)).all()
    return [{"id":r.id,"channel":r.channel,"recipient":r.recipient,"subject":r.subject,"status":r.status,"detail":r.detail,"created_at":r.created_at} for r in rows]

@router.get("/workspace/settings")
def get_workspace_settings(db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager"))):
    rows=db.scalars(select(WorkspaceSetting)).all()
    saved={row.key:json.loads(row.value_json) for row in rows}
    defaults={"workspace_name":"ACSS Support Workspace","timezone":"Europe/Berlin","default_language":"English","sla_hours":{"Critical":settings.sla_critical_hours,"High":settings.sla_high_hours,"Medium":settings.sla_medium_hours,"Low":settings.sla_low_hours},"notifications":{"email_enabled":bool(settings.smtp_host and settings.smtp_from_email),"chat_webhook_enabled":bool(settings.chat_webhook_url),"email_ready":bool(settings.smtp_host and settings.smtp_from_email),"chat_webhook_ready":bool(settings.chat_webhook_url)}}
    return {**defaults,**saved}

@router.put("/workspace/settings")
def update_workspace_settings(payload: dict, db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", allow_unauthenticated=not settings.auth_required))):
    allowed={"workspace_name","timezone","default_language","sla_hours","first_response_sla_hours","notifications"}
    if set(payload)-allowed: raise HTTPException(422,"Unsupported workspace setting")
    for key,value in payload.items():
        if key=="workspace_name" and (not isinstance(value,str) or not value.strip() or len(value)>100): raise HTTPException(422,"workspace_name must be 1-100 characters")
        if key=="default_language" and (not isinstance(value,str) or not value.strip() or len(value)>50): raise HTTPException(422,"default_language must be 1-50 characters")
        if key=="timezone":
            if not isinstance(value,str) or len(value)>80: raise HTTPException(422,"timezone must be a valid IANA timezone")
            try:
                from zoneinfo import ZoneInfo
                ZoneInfo(value)
            except Exception: raise HTTPException(422,"timezone must be a valid IANA timezone")
        if key in {"sla_hours","first_response_sla_hours"}:
            if not isinstance(value,dict) or set(value)!={"Critical","High","Medium","Low"} or any(isinstance(v,bool) or not isinstance(v,int) or v<1 or v>8760 for v in value.values()): raise HTTPException(422,f"{key} must define positive hours for all priorities")
        if key=="notifications" and (not isinstance(value,dict) or set(value)-{"email_enabled","chat_webhook_enabled"} or any(not isinstance(v,bool) for v in value.values())): raise HTTPException(422,"Invalid notification settings")
        row=db.get(WorkspaceSetting,key)
        if row is None: row=WorkspaceSetting(key=key,value_json=json.dumps(value),updated_by=user.email if user else "local_development"); db.add(row)
        else: row.value_json=json.dumps(value); row.updated_by=user.email if user else "local_development"
    db.commit()
    return get_workspace_settings(db,user)

@router.post("/surveys/{token}")
def submit_customer_survey(token: str, payload: dict, db: Session = Depends(get_db)):
    ticket=db.scalar(select(Ticket).where(Ticket.survey_token==token))
    if not ticket: raise HTTPException(404,"Survey link is invalid")
    if ticket.status!="Resolved": raise HTTPException(409,"Survey is available after ticket resolution")
    if db.scalar(select(CustomerSurvey).where(CustomerSurvey.ticket_id==ticket.id)): raise HTTPException(409,"Survey already submitted")
    rating=payload.get("rating"); comment=str(payload.get("comment", ""))[:2000]
    if not isinstance(rating,int) or rating<1 or rating>5: raise HTTPException(422,"rating must be an integer from 1 to 5")
    db.add(CustomerSurvey(ticket_id=ticket.id,rating=rating,comment=comment)); db.add(TicketEvent(ticket_id=ticket.id,event_type="csat_submitted",actor="customer",detail=f"Customer satisfaction rating: {rating}/5")); db.commit()
    return {"submitted":True,"message":"Thank you for your feedback"}

@router.get("/analytics/operational")
def operational_analytics(db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager"))):
    tickets=db.scalars(select(Ticket)).all(); now=datetime.now(timezone.utc)
    as_utc=lambda value: value.replace(tzinfo=timezone.utc) if value and value.tzinfo is None else (value.astimezone(timezone.utc) if value else None)
    durations=lambda values: round(sum(values)/len(values),2) if values else None
    first=[(t.first_response_at-t.created_at).total_seconds()/3600 for t in tickets if t.first_response_at and t.created_at]
    resolution=[(t.resolved_at-t.created_at).total_seconds()/3600 for t in tickets if t.resolved_at and t.created_at]
    due=[t for t in tickets if t.sla_due_at]
    completed=[t for t in due if t.status=="Resolved"]
    on_time=sum(1 for t in completed if t.resolved_at and as_utc(t.resolved_at)<=as_utc(t.sla_due_at))
    breached_open=sum(1 for t in due if t.status!="Resolved" and as_utc(t.sla_due_at)<now)
    response_due=[t for t in tickets if t.first_response_due_at]
    response_completed=[t for t in response_due if t.first_response_at]
    response_on_time=sum(1 for t in response_completed if as_utc(t.first_response_at)<=as_utc(t.first_response_due_at))
    response_breached_open=sum(1 for t in response_due if not t.first_response_at and as_utc(t.first_response_due_at)<now)
    surveys=db.scalars(select(CustomerSurvey)).all()
    return {"first_response_avg_hours":durations(first),"resolution_avg_hours":durations(resolution),"sla_compliance_percent":round(100*on_time/len(completed),1) if completed else None,"sla_completed_count":len(completed),"sla_breached_open_count":breached_open,"first_response_sla_compliance_percent":round(100*response_on_time/len(response_completed),1) if response_completed else None,"first_response_sla_completed_count":len(response_completed),"first_response_sla_breached_open_count":response_breached_open,"csat_average":round(sum(s.rating for s in surveys)/len(surveys),2) if surveys else None,"csat_responses":len(surveys),"resolved_count":len(resolution),"reopened_count":sum(1 for e in db.scalars(select(TicketEvent).where(TicketEvent.event_type=="ticket_updated")).all() if "Resolved ->" in e.detail)}

@router.get("/mlops/drift")
def model_drift(db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager"))):
    now=datetime.now(timezone.utc); current_since=now-timedelta(hours=24); reference_since=now-timedelta(days=8)
    rows=db.scalars(select(ModelObservation).where(ModelObservation.created_at>=reference_since, ModelObservation.source=="trained_multilingual_classifier")).all()
    results={}
    as_utc=lambda value: value.replace(tzinfo=timezone.utc) if value and value.tzinfo is None else (value.astimezone(timezone.utc) if value else None)
    for task in ("priority","queue","type"):
        ref=[r for r in rows if r.task==task and as_utc(r.created_at)<current_since]; cur=[r for r in rows if r.task==task and as_utc(r.created_at)>=current_since]
        labels=set(r.label for r in ref+cur); total_ref=max(1,len(ref)); total_cur=max(1,len(cur))
        psi=0.0
        for label in labels:
            p=max(sum(r.label==label for r in ref)/total_ref,0.001); q=max(sum(r.label==label for r in cur)/total_cur,0.001); psi+=(q-p)*__import__('math').log(q/p)
        results[task]={"reference_observations":len(ref),"current_observations":len(cur),"label_distribution_psi":round(psi,4) if ref and cur else None,"status":"alert" if ref and cur and psi>=0.25 else "watch" if ref and cur and psi>=0.1 else "insufficient_data" if not ref or not cur else "stable"}
    return {"window":"24h current vs preceding 7 days","method":"prediction-label population stability index (PSI); not raw-text drift","tasks":results,"note":"Signals are monitoring indicators, not proof of model degradation. Review sample sizes and label changes."}

@router.get("/mlops/registry")
def mlflow_registry(user: User | None = Depends(require_roles("Admin", "Support Manager", allow_unauthenticated=False))):
    try:
        from mlflow import MlflowClient
        client=MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
        models=client.search_registered_models(max_results=100)
        return {"models":[{"name":m.name,"description":m.description,"versions":[{"version":v.version,"stage":v.current_stage,"aliases":list(v.aliases or []),"status":str(v.status),"lifecycle":v.tags.get("acss.lifecycle_state")} for v in m.latest_versions]} for m in models]}
    except ImportError: raise HTTPException(503,"Install requirements-mlops.txt to enable model registry operations")
    except Exception as exc: raise HTTPException(503,f"MLflow registry unavailable: {type(exc).__name__}")

@router.post("/mlops/register")
def register_mlflow_model(payload: dict, user: User | None = Depends(require_roles("Admin", allow_unauthenticated=False))):
    required={"run_id","model_name","minimums"}
    if not required.issubset(payload) or set(payload)-required-{"logged_model_name"}: raise HTTPException(422,"run_id, model_name, and minimums are required")
    import re
    if not isinstance(payload["run_id"],str) or not re.fullmatch(r"[A-Za-z0-9_-]{8,64}",payload["run_id"]): raise HTTPException(422,"run_id format is invalid")
    if not isinstance(payload["model_name"],str) or not payload["model_name"].strip() or len(payload["model_name"])>250: raise HTTPException(422,"model_name must be 1-250 characters")
    if not isinstance(payload["minimums"],dict) or not payload["minimums"]: raise HTTPException(422,"minimums must be a non-empty metric threshold object")
    try:
        os.environ["MLFLOW_TRACKING_URI"] = settings.mlflow_tracking_uri
        from mlops.mlflow.registry import register_run_model
        version=register_run_model(payload["run_id"],payload["model_name"],minimums=payload["minimums"],logged_model_name=payload.get("logged_model_name","model"))
        return {"registered":True,"model_name":payload["model_name"],"version":version,"lifecycle":"Staging"}
    except ImportError: raise HTTPException(503,"Install requirements-mlops.txt to enable model registry operations")
    except (ValueError,TypeError,RuntimeError, OSError) as exc: raise HTTPException(422,str(exc))
    except Exception as exc: raise HTTPException(503,f"MLflow registry operation failed: {type(exc).__name__}")

@router.post("/mlops/promote")
def promote_mlflow_model(payload: dict, user: User | None = Depends(require_roles("Admin", allow_unauthenticated=False))):
    if set(payload)!={"model_name","version","minimums","alias"} or payload.get("alias") not in {"candidate","champion"}: raise HTTPException(422,"Provide model_name, version, minimums, and alias candidate/champion")
    if not str(payload["version"]).isdigit() or int(payload["version"])<1: raise HTTPException(422,"version must be a positive integer")
    if not isinstance(payload["minimums"],dict) or not payload["minimums"]: raise HTTPException(422,"minimums must be a non-empty metric threshold object")
    try:
        os.environ["MLFLOW_TRACKING_URI"] = settings.mlflow_tracking_uri
        from mlops.mlflow.registry import promote_model
        promote_model(payload["model_name"],payload["version"],minimums=payload["minimums"],alias=payload["alias"])
        return {"promoted":True,"model_name":payload["model_name"],"version":str(payload["version"]),"alias":payload["alias"]}
    except ImportError: raise HTTPException(503,"Install requirements-mlops.txt to enable model registry operations")
    except (ValueError,TypeError,RuntimeError, OSError) as exc: raise HTTPException(422,str(exc))
    except Exception as exc: raise HTTPException(503,f"MLflow registry operation failed: {type(exc).__name__}")

@router.post("/knowledge/reindex")
def reindex_knowledge(db: Session = Depends(get_db), user: User | None = Depends(require_roles("Admin", "Support Manager"))):
    return index_documents(db)

@router.get("/mlops/status")
def mlops_status(user: User | None = Depends(require_roles("Admin", "Support Manager"))):
    model_root = Path(settings.model_dir)
    metadata_path = model_root / "metadata.json"
    metadata = None
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            metadata = None
    artifacts = {name: (model_root / f"multilingual_{name}.joblib").is_file() for name in ("priority", "queue", "type")}
    mlflow_url = settings.mlflow_tracking_uri.rstrip("/") + "/health"
    try:
        with urlopen(mlflow_url, timeout=2) as response:
            mlflow_state = "available" if response.status == 200 else "unhealthy"
    except (URLError, HTTPError, TimeoutError, OSError):
        mlflow_state = "unavailable"
    registry_connected=False
    if mlflow_state == "available":
        try:
            from mlflow import MlflowClient
            registry_connected = MlflowClient(tracking_uri=settings.mlflow_tracking_uri).search_registered_models(max_results=1) is not None
        except Exception:
            registry_connected=False
    return {
        "mlflow": {"status": mlflow_state, "tracking_uri": settings.mlflow_tracking_uri},
        "classifier_artifacts": artifacts,
        "classifier_ready": all(artifacts.values()),
        "metadata": metadata,
        "registry_connected": registry_connected,
        "monitoring_connected": True,
        "monitoring_mode": "database-backed prediction-label PSI",
    }
