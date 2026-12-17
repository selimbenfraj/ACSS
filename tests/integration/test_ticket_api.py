from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
import pytest
from sqlalchemy.orm import Session

from backend.app.api.dependencies_tickets import get_ticket_repository
from backend.app.api.v1.tickets import router
from backend.app.database.session import TicketBase
from backend.app.repositories.ticket_repository import TicketRepository


def test_ticket_http_create_filter_triage_and_agent_override(monkeypatch, caplog):
    monkeypatch.setenv("ACSS_ENVIRONMENT", "development")
    monkeypatch.setenv("ACSS_TICKETS_DEV_ACCESS", "true")
    monkeypatch.setenv("ACSS_CATEGORY_MODEL_LANES", "EXTERNAL_CUSTOMER")
    monkeypatch.setenv("ACSS_CATEGORY_MODEL_LANGUAGES", "en")
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    TicketBase.metadata.create_all(engine)
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/tickets")

    def repository_override():
        session = Session(engine, expire_on_commit=False)
        try:
            yield TicketRepository(session)
        finally:
            session.close()

    app.dependency_overrides[get_ticket_repository] = repository_override
    try:
        with TestClient(app) as client:
            created = client.post("/api/v1/tickets", headers={"Idempotency-Key": "fixture-1"}, json={"lane": "EXTERNAL_CUSTOMER", "language_code": "en", "subject": "Duplicate payment", "description": "Synthetic subscription was charged twice"})
            assert created.status_code == 201
            ticket_id = created.json()["id"]
            listed = client.get("/api/v1/tickets?lane=EXTERNAL_CUSTOMER&page=1&page_size=10")
            assert listed.status_code == 200 and listed.json()["total"] == 1
            triage = client.post(f"/api/v1/tickets/{ticket_id}/triage")
            assert triage.status_code == 200
            assert triage.json()["category"]["status"] == "UNAVAILABLE"
            assert triage.json()["routing"]["team"] == "CUSTOMER_BILLING"
            assert triage.json()["requires_manual_review"] is True
            review = client.post(f"/api/v1/tickets/{ticket_id}/review", json={"attribute": "priority", "action": "OVERRIDE", "final_value": "LOW", "override_reason": "Synthetic agent review", "agent_ref": "agent-fixture"})
            assert review.status_code == 201
            fetched = client.get(f"/api/v1/tickets/{ticket_id}")
            assert fetched.status_code == 200
            assert fetched.json()["approved_priority"] == "LOW"
            assert fetched.json()["subject"] == "Duplicate payment"
            assert client.get("/api/v1/tickets/missing").status_code == 404
            assert "Synthetic subscription was charged twice" not in caplog.text
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


@pytest.mark.parametrize("environment", ["staging", "production"])
def test_ticket_api_fails_closed_without_authentication_provider(monkeypatch, environment):
    monkeypatch.setenv("ACSS_ENVIRONMENT", environment)
    monkeypatch.setenv("ACSS_TICKETS_DEV_ACCESS", "true")
    app = FastAPI()
    app.include_router(router, prefix="/api/v1/tickets")
    with TestClient(app) as client:
        response = client.get("/api/v1/tickets")
    assert response.status_code == 503
    assert response.json() == {"detail": "Ticket authentication is not configured"}


def test_openapi_preserves_classification_and_exposes_ticket_contract():
    from backend.app.main import app

    schema = app.openapi()
    paths = schema["paths"]
    assert "/api/v1/ai/classify" in paths
    assert "/api/v1/tickets" in paths
    assert "/api/v1/tickets/{ticket_id}/triage" in paths
    assert "/api/v1/tickets/{ticket_id}/review" in paths
