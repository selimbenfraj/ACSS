"""Synthetic HTTP integration tests for the ticket-scoped RAG workflow."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from ai_engine.rag.embeddings import EmbeddingUnavailable
from ai_engine.rag.generator import GenerationUnavailable
from backend.app.database.session import TicketBase, TicketDatabase
from backend.app.main import app
from backend.app.models.knowledge_document import KnowledgeDocument
from backend.app.services.rag_service import RagService


class DisabledLocalEmbedder:
    model_id = "unavailable-local"

    def embed_queries(self, texts):
        raise EmbeddingUnavailable("not configured in deterministic test")

    def embed_passages(self, texts):
        raise EmbeddingUnavailable("not configured in deterministic test")


class DisabledVectorStore:
    def search(self, *args, **kwargs):
        raise AssertionError("Dense retrieval must not run without embeddings")

    def upsert(self, *args, **kwargs):
        raise AssertionError("Dense indexing must not run without embeddings")


class DisabledGenerator:
    provider = "ollama-local"
    model = None

    def generate(self, prompt, **_kwargs):
        raise GenerationUnavailable("synthetic test keeps LLM disabled")


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("ACSS_ENVIRONMENT", "development")
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    monkeypatch.setenv("ACSS_TICKETS_DEV_ACCESS", "true")
    monkeypatch.setenv("ACSS_RAG_MIN_DENSE_SCORE", "0")
    monkeypatch.setenv("ACSS_RAG_MIN_BM25_SCORE", "0")
    engine = create_engine(f"sqlite:///{(tmp_path / 'chapter50.sqlite3').as_posix()}")
    import backend.app.models.knowledge_document  # noqa: F401
    import backend.app.models.ticket  # noqa: F401

    TicketBase.metadata.create_all(engine)
    database = TicketDatabase.__new__(TicketDatabase)
    database.engine = engine
    from sqlalchemy.orm import sessionmaker
    database._sessions = sessionmaker(engine, expire_on_commit=False)
    app.state.ticket_database = database
    app.state.rag_service = RagService(
        embedder=DisabledLocalEmbedder(),
        vector_store=DisabledVectorStore(),
        generator=DisabledGenerator(),
    )
    try:
        with TestClient(app) as value:
            yield value
    finally:
        app.state.ticket_database = None
        app.state.rag_service = None
        engine.dispose()


def _create_ticket(client, lane: str, subject: str) -> str:
    response = client.post(
        "/api/v1/tickets",
        json={"lane": lane, "language_code": "en", "subject": subject, "description": f"Synthetic issue: {subject}"},
    )
    assert response.status_code == 201
    return response.json()["id"]


def _publish_txt(client, title: str, scope: str, body: str) -> dict:
    response = client.post(
        "/api/v1/knowledge/documents",
        params={"title": title, "visibility_scope": scope, "language": "en"},
        headers={"X-Document-Filename": f"{title}.txt", "Content-Type": "application/octet-stream"},
        content=body.encode(),
    )
    assert response.status_code == 201, response.text
    document = response.json()
    ingested = client.post(f"/api/v1/knowledge/documents/{document['row_id']}/ingest")
    assert ingested.status_code == 200, ingested.text
    approved = client.patch(
        f"/api/v1/knowledge/documents/{document['row_id']}/publication",
        params={"status": "APPROVED"},
    )
    assert approved.status_code == 200, approved.text
    return approved.json()


def test_knowledge_upload_is_sanitized_ingested_and_published_without_dense_provider(client, caplog):
    private_marker = "synthetic.person@example.invalid"
    response = client.post(
        "/api/v1/knowledge/documents",
        params={"title": f"VPN reset {private_marker}", "visibility_scope": "INTERNAL_IT", "language": "en"},
        headers={"X-Document-Filename": f"{private_marker}.txt", "Content-Type": "application/octet-stream"},
        content=f"Reset the VPN profile. Contact {private_marker} for support.".encode(),
    )
    assert response.status_code == 201, response.text
    assert private_marker not in response.text
    assert private_marker not in caplog.text
    document = response.json()
    ingested = client.post(f"/api/v1/knowledge/documents/{document['row_id']}/ingest")
    assert ingested.status_code == 200
    assert ingested.json()["dense_index_status"] == "UNAVAILABLE"
    published = client.patch(
        f"/api/v1/knowledge/documents/{document['row_id']}/publication",
        params={"status": "APPROVED"},
    )
    assert published.status_code == 200
    with app.state.ticket_database.session() as session:
        stored = session.get(KnowledgeDocument, document["row_id"])
        assert private_marker not in stored.content
        assert "[EMAIL]" in stored.content


def test_retrieval_is_server_lane_scoped_and_draft_abstains_when_llm_unavailable(client):
    _publish_txt(client, "Internal VPN", "INTERNAL_IT", "Reset internal VPN profile and renew certificate.")
    _publish_txt(client, "External billing", "EXTERNAL_CUSTOMER", "Check invoice and billing receipt status.")
    internal_ticket = _create_ticket(client, "INTERNAL_IT", "VPN profile reset")
    external_ticket = _create_ticket(client, "EXTERNAL_CUSTOMER", "VPN profile reset")

    internal = client.post("/api/v1/rag/retrieve", json={"ticket_id": internal_ticket})
    external = client.post("/api/v1/rag/retrieve", json={"ticket_id": external_ticket})
    assert internal.status_code == external.status_code == 200
    assert {item["title"] for item in internal.json()["evidence"]} == {"Internal VPN"}
    assert all(item["title"] != "Internal VPN" for item in external.json()["evidence"])
    assert internal.json()["retrieval_mode"] == "bm25_only"
    assert "multilingual_embeddings" in internal.json()["unavailable_capabilities"]
    override = client.post("/api/v1/rag/retrieve", json={"ticket_id": external_ticket, "lane": "INTERNAL_IT"})
    assert override.status_code == 422

    draft = client.post(f"/api/v1/tickets/{internal_ticket}/drafts")
    assert draft.status_code == 201, draft.text
    assert draft.json()["evidence_status"] == "GENERATION_UNAVAILABLE"
    assert draft.json()["requires_human_review"] is True
    assert draft.json()["draft_text"] is None
    assert draft.json()["evidence"]
    listed = client.get(f"/api/v1/tickets/{internal_ticket}/drafts")
    assert listed.status_code == 200 and len(listed.json()["items"]) == 1
    rejected = client.post(
        f"/api/v1/tickets/{internal_ticket}/drafts/{draft.json()['id']}/review",
        json={"action": "REJECT", "reason": "Synthetic review fixture", "agent_ref": "synthetic-agent"},
    )
    assert rejected.status_code == 201
    assert rejected.json()["action"] == "REJECT"
    duplicate_decision = client.post(
        f"/api/v1/tickets/{internal_ticket}/drafts/{draft.json()['id']}/review",
        json={"action": "REJECT", "agent_ref": "synthetic-agent"},
    )
    assert duplicate_decision.status_code == 409


def test_missing_ticket_is_not_revealed_as_a_retrieval_scope(client):
    response = client.post("/api/v1/rag/retrieve", json={"ticket_id": "missing-synthetic-ticket"})
    assert response.status_code == 404
    assert response.json() == {"detail": "Ticket or RAG resource was not found"}


def test_rag_endpoints_remain_closed_without_explicit_development_access(client, monkeypatch):
    monkeypatch.setenv("ACSS_TICKETS_DEV_ACCESS", "false")
    response = client.get("/api/v1/knowledge/documents")
    assert response.status_code == 503
    assert response.json()["detail"] == "Ticket authentication is not configured"
