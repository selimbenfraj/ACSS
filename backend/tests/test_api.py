import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.database.session import Base, get_db

@pytest.fixture()
def client():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    Base.metadata.create_all(bind=engine)
    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()
    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)
    engine.dispose()

def test_ticket_create_list_and_triage(client):
    response = client.post("/api/v1/tickets", json={
        "title": "Unable to access VPN",
        "description": "Cannot access company VPN and it is blocking an important meeting.",
        "lane": "Internal", "requester_name": "Test Employee"
    })
    assert response.status_code == 201
    ticket = response.json()
    assert ticket["reference"].startswith("SUP-")
    assert ticket["category"]
    assert ticket["team"]
    assert ticket["priority"] in {"Critical", "High", "Medium", "Low"}
    assert ticket["classification_source"] in {"trained_multilingual_classifier", "rules_fallback"}
    assert len(client.get("/api/v1/tickets").json()) == 1

def test_feedback_edit_and_approve(client):
    created = client.post("/api/v1/tickets", json={
        "title": "Invoice question", "description": "Please explain an invoice charge."
    }).json()
    ref = created["reference"]
    edited = client.post(f"/api/v1/tickets/{ref}/feedback", json={
        "action": "edited", "response_text": "Reviewed by the support team."
    })
    assert edited.status_code == 200
    assert edited.json()["ai_draft"] == "Reviewed by the support team."
    approved = client.post(f"/api/v1/tickets/{ref}/feedback", json={"action": "approved"})
    assert approved.status_code == 200
    assert approved.json()["status"] == "Open"
    assert approved.json()["feedback"] == "Approved"

def test_analytics_summary(client):
    client.post("/api/v1/tickets", json={"title": "Need account access", "description": "Cannot log into my account."})
    response = client.get("/api/v1/analytics/summary")
    assert response.status_code == 200
    assert response.json()["total_tickets"] == 1


def test_classifier_endpoint_returns_model_provenance(client):
    response = client.post("/api/v1/ai/classify", json={
        "text": "Urgent database outage affecting production users; please investigate immediately."
    })
    assert response.status_code == 200
    result = response.json()
    assert result["predictions"]["priority"]["label"].lower() in {"low", "medium", "high"}
    assert result["classification_source"] in {"trained_multilingual_classifier", "rules_fallback"}
    assert result["confidence_semantics"]


def test_ticket_audit_events_are_persisted(client):
    created = client.post("/api/v1/tickets", json={
        "title": "VPN access issue", "description": "Employee cannot access VPN."
    }).json()
    ref = created["reference"]
    updated = client.patch(f"/api/v1/tickets/{ref}", json={"status": "In progress", "assignee": "Agent One"})
    assert updated.status_code == 200
    client.post(f"/api/v1/tickets/{ref}/feedback", json={"action": "approved", "reviewer": "Agent One"})
    events = client.get(f"/api/v1/tickets/{ref}/events")
    assert events.status_code == 200
    kinds = [event["event_type"] for event in events.json()]
    assert kinds == ["ticket_created", "ticket_updated", "draft_approved"]
    activity = client.get("/api/v1/activity/recent")
    assert activity.status_code == 200
    assert len(activity.json()) == 3


def test_incident_endpoint_reports_detector_and_human_review_note(client):
    response = client.get("/api/v1/incidents/anomalies")
    assert response.status_code == 200
    assert response.json()["detector"] == "hourly_volume_zscore_plus_critical_queue"
    assert "human verification" in response.json()["note"].lower()


def test_knowledge_upload_and_vector_search(client, tmp_path, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "knowledge_dir", str(tmp_path))
    uploaded = client.post("/api/v1/knowledge/upload", files={
        "file": ("vpn-policy.md", "VPN password resets are completed in the identity portal.", "text/markdown")
    })
    assert uploaded.status_code == 201
    assert uploaded.json()["name"] == "vpn-policy.md"
    results = client.post("/api/v1/knowledge/search", json={"query": "VPN password reset identity portal"})
    assert results.status_code == 200
    assert results.json()["retrieval_mode"] == "sparse_tfidf_vector_search"
    assert results.json()["results"][0]["citation"] == "[1]"
    ticket = client.post("/api/v1/tickets", json={
        "title": "VPN password reset", "description": "How can I reset the VPN password in the identity portal?"
    })
    assert ticket.status_code == 201
    assert ticket.json()["ai_generation_source"] == "extractive_grounded_fallback"
    assert "[1]" in ticket.json()["ai_draft"]
    assert '"source": "vpn-policy.md"' in ticket.json()["ai_citations_json"]


def test_knowledge_upload_rejects_unsupported_file(client):
    response = client.post("/api/v1/knowledge/upload", files={
        "file": ("payload.exe", b"not a knowledge document", "application/octet-stream")
    })
    assert response.status_code == 415


def test_mlops_status_checks_artifacts_and_endpoint(client):
    response = client.get("/api/v1/mlops/status")
    assert response.status_code == 200
    body = response.json()
    assert set(body["classifier_artifacts"]) == {"priority", "queue", "type"}
    assert "mlflow" in body
    assert "registry_connected" in body
    assert body["classifier_ready"] is True


def test_sla_timestamps_and_operational_analytics(client):
    created = client.post("/api/v1/tickets", json={
        "title": "Account access issue", "description": "Cannot access my account.",
        "requester_email": "customer@example.test"
    }).json()
    assert created["sla_due_at"]
    assert created["first_response_due_at"]
    ref = created["reference"]
    response = client.patch(f"/api/v1/tickets/{ref}", json={"status": "In progress"})
    assert response.json()["first_response_at"] is None
    resolved = client.patch(f"/api/v1/tickets/{ref}", json={"status": "Resolved"})
    assert resolved.json()["resolved_at"]
    metrics = client.get("/api/v1/analytics/operational")
    assert metrics.status_code == 200
    assert metrics.json()["resolved_count"] == 1
    assert metrics.json()["sla_completed_count"] == 1


def test_customer_survey_is_single_use_and_updates_csat(client):
    created = client.post("/api/v1/tickets", json={
        "title": "Support request", "description": "Please help me with my account."
    }).json()
    ref = created["reference"]
    client.patch(f"/api/v1/tickets/{ref}", json={"status": "Resolved"})
    token = created["survey_token"]
    submitted = client.post(f"/api/v1/surveys/{token}", json={"rating": 5, "comment": "Helpful support"})
    assert submitted.status_code == 200
    duplicate = client.post(f"/api/v1/surveys/{token}", json={"rating": 4})
    assert duplicate.status_code == 409
    metrics = client.get("/api/v1/analytics/operational").json()
    assert metrics["csat_average"] == 5.0
    assert metrics["csat_responses"] == 1


def test_workspace_settings_are_persisted(client):
    payload = {"workspace_name": "ACSS Test", "timezone": "Europe/Berlin", "default_language": "English",
               "sla_hours": {"Critical": 2, "High": 6, "Medium": 18, "Low": 48},
               "first_response_sla_hours": {"Critical": 1, "High": 2, "Medium": 4, "Low": 8},
               "notifications": {"email_enabled": False, "chat_webhook_enabled": False}}
    response = client.put("/api/v1/workspace/settings", json=payload)
    assert response.status_code == 200
    loaded = client.get("/api/v1/workspace/settings")
    assert loaded.json()["workspace_name"] == "ACSS Test"
    assert loaded.json()["sla_hours"]["Critical"] == 2
    assert loaded.json()["first_response_sla_hours"]["Low"] == 8


def test_email_response_requires_approval_and_logs_unconfigured_channel(client):
    created = client.post("/api/v1/tickets", json={
        "title": "Email delivery test", "description": "Please send me the support answer.",
        "requester_email": "customer@example.test"
    }).json()
    ref = created["reference"]
    blocked = client.post(f"/api/v1/tickets/{ref}/send-response")
    assert blocked.status_code == 409
    client.post(f"/api/v1/tickets/{ref}/feedback", json={"action": "approved"})
    delivered = client.post(f"/api/v1/tickets/{ref}/send-response")
    assert delivered.status_code == 200
    assert delivered.json()["status"] == "not_configured"
    logs = client.get("/api/v1/notifications/recent")
    assert logs.status_code == 200
    assert logs.json()[0]["status"] == "not_configured"


def test_prediction_label_drift_endpoint_is_explicit_about_sample_limits(client):
    response = client.get("/api/v1/mlops/drift")
    assert response.status_code == 200
    assert response.json()["method"].startswith("prediction-label")
    assert response.json()["tasks"]["priority"]["status"] == "insufficient_data"


def test_email_delivery_sets_first_response_timestamp(client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "smtp_host", "smtp.example.test")
    monkeypatch.setattr(settings, "smtp_from_email", "support@example.test")
    class FakeSMTP:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def ehlo(self): pass
        def starttls(self, **kwargs): pass
        def login(self, *args): pass
        def send_message(self, message): self.message=message
    monkeypatch.setattr("app.services.notification_service.smtplib.SMTP", FakeSMTP)
    created=client.post("/api/v1/tickets",json={"title":"Email test","description":"Please respond to my question.","requester_email":"person@example.test"}).json()
    client.post(f"/api/v1/tickets/{created['reference']}/feedback",json={"action":"approved"})
    response=client.post(f"/api/v1/tickets/{created['reference']}/send-response")
    assert response.json()["sent"] is True
    ticket=client.get(f"/api/v1/tickets/{created['reference']}").json()
    assert ticket["first_response_at"] is not None
    metrics=client.get("/api/v1/analytics/operational").json()
    assert metrics["first_response_sla_completed_count"] == 1
    assert metrics["first_response_sla_compliance_percent"] == 100.0


def test_chat_webhook_response_is_recorded_as_team_channel_delivery(client, monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings,"chat_webhook_url","https://hooks.example.test/acss")
    class FakeResponse:
        status=200
        def __enter__(self): return self
        def __exit__(self,*args): pass
    monkeypatch.setattr("app.services.notification_service.urlopen",lambda *args,**kwargs: FakeResponse())
    created=client.post("/api/v1/tickets",json={"title":"Chat notify","description":"Please review this support request."}).json()
    client.post(f"/api/v1/tickets/{created['reference']}/feedback",json={"action":"approved"})
    response=client.post(f"/api/v1/tickets/{created['reference']}/send-response?channel=chat")
    assert response.json()["sent"] is True
    logs=client.get("/api/v1/notifications/recent").json()
    assert any(row["channel"]=="chat_webhook" and row["status"]=="sent" for row in logs)


def test_knowledge_summary_and_reindex_endpoint_report_active_backend(client):
    summary = client.get("/api/v1/knowledge/summary")
    assert summary.status_code == 200
    assert summary.json()["retrieval_mode"] in {"sparse_tfidf_vector_search", "dense_sentence_transformer_qdrant"}
    reindexed = client.post("/api/v1/knowledge/reindex")
    assert reindexed.status_code == 200
    assert reindexed.json()["mode"] in {"sparse_tfidf_vector_search", "dense_sentence_transformer_qdrant"}


def test_prediction_drift_uses_persisted_observations(client):
    from datetime import datetime, timedelta, timezone
    from app.database.session import get_db
    # The test client fixture owns a static SQLite database; access it through the override.
    generator = app.dependency_overrides[get_db]()
    db = next(generator)
    from app.models.operations import ModelObservation
    now = datetime.now(timezone.utc)
    db.add_all([
        ModelObservation(task="priority", label="Low", confidence=.8, source="trained_multilingual_classifier", created_at=now-timedelta(days=2)),
        ModelObservation(task="priority", label="Low", confidence=.8, source="trained_multilingual_classifier", created_at=now-timedelta(days=2)),
        ModelObservation(task="priority", label="Critical", confidence=.8, source="trained_multilingual_classifier", created_at=now-timedelta(hours=1)),
        ModelObservation(task="priority", label="Critical", confidence=.8, source="trained_multilingual_classifier", created_at=now-timedelta(hours=1)),
    ])
    db.commit()
    try:
        result = client.get("/api/v1/mlops/drift").json()
        assert result["tasks"]["priority"]["reference_observations"] == 2
        assert result["tasks"]["priority"]["current_observations"] == 2
        assert result["tasks"]["priority"]["label_distribution_psi"] is not None
    finally:
        db.close()
        generator.close()


def test_workspace_settings_reject_invalid_timezone_and_boolean_sla(client):
    bad_timezone = client.put("/api/v1/workspace/settings", json={"timezone": "Not/A_Timezone"})
    assert bad_timezone.status_code == 422
    bad_sla = client.put("/api/v1/workspace/settings", json={"sla_hours": {"Critical": True, "High": 2, "Medium": 3, "Low": 4}})
    assert bad_sla.status_code == 422
