from app.config import settings
from app.services.knowledge import retrieve, knowledge_summary
from app.services.response_generation import generate_grounded_draft


def test_sparse_vector_retrieval_returns_citations(tmp_path, monkeypatch):
    (tmp_path / "vpn-policy.md").write_text(
        "# VPN support\nEmployees can reset their VPN password through the identity portal. "
        "If multi-factor authentication fails, contact the IT service desk.",
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "knowledge_dir", str(tmp_path))
    results = retrieve("VPN password reset identity portal", limit=2)
    assert results
    assert results[0]["source"] == "vpn-policy.md"
    assert results[0]["citation"] == "[1]"
    assert results[0]["score"] > 0
    assert knowledge_summary()["retrieval_mode"] == "sparse_tfidf_vector_search"


def test_grounded_fallback_cites_retrieved_passage(monkeypatch):
    monkeypatch.setattr(settings, "llm_enabled", False)
    source = [{"source": "vpn-policy.md", "chunk": 1, "citation": "[1]", "content": "Reset VPN password through the identity portal.", "score": 0.7, "source_id": "abc"}]
    result = generate_grounded_draft("VPN access", "I forgot my VPN password", source)
    assert result["generation_source"] == "extractive_grounded_fallback"
    assert "[1]" in result["text"]
    assert result["citations"][0]["source"] == "vpn-policy.md"


def test_no_source_draft_does_not_invent_solution(monkeypatch):
    monkeypatch.setattr(settings, "llm_enabled", False)
    result = generate_grounded_draft("Billing question", "Please explain this charge", [])
    assert result["generation_source"] == "human_review_required"
    assert "verified knowledge-base passage" in result["text"]


def test_dense_embeddings_are_persisted_and_reused(tmp_path, monkeypatch):
    import numpy as np
    from sqlalchemy import create_engine, select, func
    from sqlalchemy.orm import sessionmaker
    from app.database.session import Base
    from app.models.operations import KnowledgeChunk
    from app.services import knowledge

    (tmp_path / "policy.md").write_text("Reset passwords in the identity portal. Contact IT for account lockouts.", encoding="utf-8")
    monkeypatch.setattr(settings, "knowledge_dir", str(tmp_path))
    monkeypatch.setattr(settings, "embedding_enabled", True)
    class FakeEmbedder:
        def encode(self, texts, **kwargs):
            return np.array([[1.0, 0.0] if "password" in text.lower() else [0.0, 1.0] for text in texts])
    monkeypatch.setattr(knowledge, "_embedder", lambda name: FakeEmbedder())
    qdrant_points = {}
    def fake_qdrant(method, path, payload=None):
        if method == "GET": return {"result": {"status": "green"}}
        if path.endswith("/points?wait=true"):
            qdrant_points.update({point["id"]: point for point in payload["points"]})
            return {"result": {"status": "completed"}}
        if path.endswith("/points/search"):
            query = np.asarray(payload["vector"])
            ranked=[]
            for point in qdrant_points.values():
                vector=np.asarray(point["vector"])
                score=float(np.dot(query,vector)/(np.linalg.norm(query)*np.linalg.norm(vector)+1e-12))
                if score >= payload.get("score_threshold",0): ranked.append({"payload":point["payload"],"score":score})
            return {"result":sorted(ranked,key=lambda x:x["score"],reverse=True)[:payload["limit"]]}
        if path.endswith("/points/delete?wait=true"):
            for point_id in payload["points"]: qdrant_points.pop(point_id,None)
            return {"result": {"status": "completed"}}
        if method == "PUT": return {"result": {"status": "created"}}
        raise AssertionError((method,path,payload))
    monkeypatch.setattr(knowledge, "_qdrant_request", fake_qdrant)
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    results = knowledge.retrieve("password reset", db=session)
    assert results and results[0]["retrieval_mode"] == "dense_sentence_transformer_qdrant"
    stored = session.scalar(select(func.count(KnowledgeChunk.id)))
    assert stored == 1
    assert len(qdrant_points) == 1
    # A second query uses the persisted embedding rather than creating another chunk.
    knowledge.retrieve("password help", db=session)
    assert session.scalar(select(func.count(KnowledgeChunk.id))) == 1
    session.close(); engine.dispose()
