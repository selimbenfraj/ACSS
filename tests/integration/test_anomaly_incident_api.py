import asyncio
from datetime import datetime, timezone

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.pool import StaticPool
from sqlalchemy.orm import Session

from backend.app.api.dependencies_tickets import get_ticket_repository, require_ticket_access
from backend.app.api.v1.incidents import router
from backend.app.database.session import TicketBase
from backend.app.models.anomaly import AnomalyWorkerHeartbeat, IncidentAlert, IncidentCandidate, IncidentTicketSuggestion, IncidentTicketLink
from backend.app.models.ticket import Ticket
from backend.app.repositories.ticket_repository import TicketRepository
from backend.app.services.rag_service import RetrievalResult
from ai_engine.rag.retriever import RetrievalHit


def test_incident_review_and_alert_acknowledgment_are_persisted_and_lane_scoped():
    async def scenario():
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        TicketBase.metadata.create_all(engine)
        session = Session(engine, expire_on_commit=False)
        now = datetime.now(timezone.utc)
        incident = IncidentCandidate(id="incident-internal", dedupe_key="a" * 64,
            lane="INTERNAL_IT", service_key="VPN", status="SUSPECTED", severity="LOW",
            first_observed_at=now, last_observed_at=now, related_ticket_count=0,
            ai_recommendation_json={"human_confirmation_required": True}, version=1)
        alert = IncidentAlert(id="alert-internal", incident_id=incident.id,
            lane=incident.lane, severity=incident.severity, status="OPEN",
            explanation="Synthetic test candidate", evidence_json={"ticket_count": 9})
        session.add_all([incident, alert])
        ticket = Ticket(id="ticket-synthetic", lane="INTERNAL_IT", subject="synthetic", description="synthetic")
        suggestion = IncidentTicketSuggestion(incident_id=incident.id, ticket_id=ticket.id, lane=incident.lane,
            service_key=incident.service_key, status="SUGGESTED", reason_code="SAME_ANOMALOUS_WINDOW", version=1)
        session.add_all([ticket, suggestion])
        session.commit()
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/incidents")
        app.dependency_overrides[require_ticket_access] = lambda: None
        app.dependency_overrides[get_ticket_repository] = lambda: TicketRepository(session)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            listed = await client.get("/api/v1/incidents?lane=INTERNAL_IT")
            assert listed.status_code == 200
            assert listed.json()["total"] == 1
            assert listed.json()["items"][0]["ticket_suggestions"][0]["status"] == "SUGGESTED"
            review = await client.patch("/api/v1/incidents/incident-internal/review", json={
                "expected_version": 1, "decision": "CONFIRM", "actor_ref": "synthetic-reviewer", "reason": "test only"
            })
            assert review.status_code == 200
            assert review.json()["status"] == "CONFIRMED"
            assert len(review.json()["human_decision"]) == 1
            assert review.json()["ai_recommendation"]["human_confirmation_required"] is True
            conflict = await client.patch("/api/v1/incidents/incident-internal/review", json={
                "expected_version": 1, "decision": "DISMISS", "actor_ref": "synthetic-reviewer"
            })
            assert conflict.status_code == 409
            ticket_review = await client.patch("/api/v1/incidents/incident-internal/tickets/ticket-synthetic/review", json={
                "expected_version": 1, "decision": "CONFIRM", "actor_ref": "synthetic-reviewer"
            })
            assert ticket_review.status_code == 200
            assert ticket_review.json()["ticket_ids"] == ["ticket-synthetic"]
            assert ticket_review.json()["related_ticket_count"] == 1
            assert session.scalar(select(func.count()).select_from(IncidentTicketLink)) == 1
            ack = await client.post("/api/v1/incidents/alerts/alert-internal/acknowledge?actor_ref=synthetic-reviewer")
            assert ack.status_code == 200
            assert ack.json()["status"] == "ACKNOWLEDGED"
        session.close()
        engine.dispose()
    asyncio.run(scenario())


def test_incident_knowledge_retrieval_is_lane_scoped_and_retrieval_only():
    async def scenario():
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        TicketBase.metadata.create_all(engine)
        session = Session(engine, expire_on_commit=False)
        now = datetime.now(timezone.utc)
        incident = IncidentCandidate(id="incident-rag", dedupe_key="b" * 64, lane="INTERNAL_IT", service_key="VPN",
            status="SUSPECTED", severity="LOW", first_observed_at=now, last_observed_at=now,
            related_ticket_count=1, ai_recommendation_json={"evidence": {"ticket_count": 12}}, version=1)
        ticket = Ticket(id="ticket-rag", lane="INTERNAL_IT", subject="synthetic safe context", description="aggregate-safe", created_at=now, updated_at=now)
        cross_lane = Ticket(id="ticket-other-lane", lane="EXTERNAL_CUSTOMER", subject="must not be retrieved", description="cross lane private content", created_at=now, updated_at=now)
        session.add_all([incident, ticket, cross_lane])
        session.flush()
        session.add_all([
            IncidentTicketLink(incident_id=incident.id, ticket_id=ticket.id),
            IncidentTicketLink(incident_id=incident.id, ticket_id=cross_lane.id),
        ])
        session.commit()

        class FakeRag:
            embedder = type("Embedder", (), {"model_id": "synthetic-provider", "revision": "fixture-v1"})()
            seen = None
            def retrieve(self, *, ticket, repository, top_k):
                self.seen = ticket
                assert ticket.lane == "INTERNAL_IT"
                assert "cross lane private content" not in ticket.description
                hit = RetrievalHit("chunk-1", "doc-1", 1, "synthetic runbook", "safe runbook excerpt", "INTERNAL_IT", "INTERNAL_IT", "en", None, "triage", 0.91, 1, "qdrant-e5-cosine-v1")
                return RetrievalResult("INTERNAL_IT", "en", [hit][:top_k], "hybrid_rrf", [], 12.5)

        fake_rag = FakeRag()
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/incidents")
        app.state.rag_service = fake_rag
        app.dependency_overrides[require_ticket_access] = lambda: None
        app.dependency_overrides[get_ticket_repository] = lambda: TicketRepository(session)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/api/v1/incidents/incident-rag/knowledge/retrieve?top_k=2")
            assert response.status_code == 200
            payload = response.json()
            assert payload["retrieval_mode"] == "hybrid_rrf"
            assert payload["evidence"][0]["document_id"] == "doc-1"
            assert payload["embedding_revision"] == "fixture-v1"
        session.close()
        engine.dispose()
    asyncio.run(scenario())


def test_worker_status_reports_unconfigured_and_current_heartbeat():
    async def scenario():
        engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
        TicketBase.metadata.create_all(engine)
        session = Session(engine, expire_on_commit=False)
        app = FastAPI()
        app.include_router(router, prefix="/api/v1/incidents")
        app.dependency_overrides[require_ticket_access] = lambda: None
        app.dependency_overrides[get_ticket_repository] = lambda: TicketRepository(session)
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            missing = await client.get("/api/v1/incidents/worker/status")
            assert missing.status_code == 200
            assert missing.json()["availability"] == "NOT_CONFIGURED"
            heartbeat = AnomalyWorkerHeartbeat(
                worker_id="acss-anomaly-worker-v1", status="AVAILABLE", updated_at=datetime.now(timezone.utc),
                last_successful_cycle_at=datetime.now(timezone.utc), processing_lag_seconds=10.0,
                cycle_duration_ms=25.0, processed_events=4, consecutive_failures=0,
                isolation_forest_state="AVAILABLE", diagnostic_code=None,
            )
            session.add(heartbeat)
            session.commit()
            current = await client.get("/api/v1/incidents/worker/status")
            assert current.status_code == 200
            assert current.json()["availability"] == "AVAILABLE"
            assert current.json()["processed_events"] == 4
            heartbeat.updated_at = datetime(2025, 1, 1, tzinfo=timezone.utc)
            session.commit()
            stale = await client.get("/api/v1/incidents/worker/status")
            assert stale.status_code == 200
            assert stale.json()["availability"] == "STALE"
            heartbeat.status = "FAILED"
            heartbeat.updated_at = datetime.now(timezone.utc)
            heartbeat.diagnostic_code = "CYCLE_FAILED"
            session.commit()
            failed = await client.get("/api/v1/incidents/worker/status")
            assert failed.status_code == 200
            assert failed.json()["availability"] == "FAILED"
            assert failed.json()["diagnostic_code"] == "CYCLE_FAILED"
        session.close()
        engine.dispose()
    asyncio.run(scenario())
