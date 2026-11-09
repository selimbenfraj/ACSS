from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.database.session import Base, engine
from app.database.migrations import ensure_ticket_classifier_columns
from app.models.ticket import Ticket  # noqa: F401
from app.models.feedback import TicketFeedback  # noqa: F401
from app.models.ticket_event import TicketEvent  # noqa: F401
from app.models.user import User  # noqa: F401
from app.models.operations import KnowledgeChunk, NotificationLog, WorkspaceSetting, CustomerSurvey, ModelObservation  # noqa: F401
from app.api.auth import router as auth_router
from app.api.router import router

if settings.auth_required and len(settings.jwt_secret) < 32:
    raise RuntimeError("AUTH_REQUIRED=true requires JWT_SECRET with at least 32 characters")

Base.metadata.create_all(bind=engine)
ensure_ticket_classifier_columns(engine)
app = FastAPI(title=settings.app_name, version="0.3.0", description="Dual-lane support ticket workflow with multilingual classification, grounded knowledge retrieval, human review, audit events, and optional authentication.")
app.add_middleware(CORSMiddleware, allow_origins=[x.strip() for x in settings.cors_origins.split(",")], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
app.include_router(auth_router)
app.include_router(router)

@app.get("/")
def root(): return {"name": settings.app_name, "docs": "/docs", "api": "/api/v1"}
