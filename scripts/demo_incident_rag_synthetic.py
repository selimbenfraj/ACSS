"""Exercise Chapter 51 retrieval against isolated synthetic SQLite/Qdrant stores."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.rag.embeddings import LocalE5SmallProvider  # noqa: E402
from ai_engine.rag.vector_store import QdrantVectorStore  # noqa: E402
from backend.app.database.session import TicketBase, TicketDatabase  # noqa: E402
from backend.app.models import anomaly as _anomaly_model  # noqa: E402, F401
from backend.app.models import knowledge_document as _knowledge_model  # noqa: E402, F401
from backend.app.models import ticket as _ticket_model  # noqa: E402, F401
from backend.app.repositories.knowledge_repository import KnowledgeRepository  # noqa: E402
from backend.app.services.rag_service import RagService  # noqa: E402


REVISION = "4a4cddf9cf6d77a61cc1c73f824ec2127773db85"


def run(*, model_path: str, root: str) -> dict:
    base = Path(root).resolve()
    if base.exists():
        raise FileExistsError("refusing to reuse an existing Chapter 51 demo directory")
    base.mkdir(parents=True)
    database = TicketDatabase(f"sqlite:///{(base / 'tickets.sqlite3').as_posix()}")
    TicketBase.metadata.create_all(database.engine)
    embedder = LocalE5SmallProvider(model_path=model_path, revision=REVISION, device="cpu")
    vector_store = QdrantVectorStore(path=str(base / "qdrant"), collection_name="acss_ch51_synthetic_v1")
    rag = RagService(embedder=embedder, vector_store=vector_store)
    session = database.session()
    try:
        knowledge = KnowledgeRepository(session)
        documents = [
            ("INTERNAL_IT", "Synthetic VPN runbook", "When the corporate VPN tunnel fails, verify the gateway certificate rotation, authentication service health, and client route configuration. Escalate sustained gateway failures to the network operations team."),
            ("EXTERNAL_CUSTOMER", "Synthetic billing runbook", "For a duplicate invoice, compare the billing cycle identifier and payment authorization record. Do not retry a charge until the invoice state is confirmed. Escalate repeated ledger mismatches to billing operations."),
        ]
        registered = []
        for lane, title, content in documents:
            record, _created = knowledge.register_document(
                title=title, filename=f"{lane.casefold()}-runbook.txt", source_type="txt",
                content=content, lane=lane, visibility_scope=lane, language="en",
                content_fingerprint=hashlib.sha256(content.encode()).hexdigest(),
            )
            knowledge.ingest_document(record.row_id, chunk_size=120, overlap=20)
            knowledge.publish_document(record.row_id)
            if rag.ingest_dense(knowledge, record.row_id) != "INDEXED":
                raise RuntimeError("synthetic local Qdrant ingestion was not indexed")
            registered.append({"lane": lane, "document_id": record.document_id, "version": record.version})
        queries = [
            {"lane": "INTERNAL_IT", "service": "VPN", "subject": "VPN certificate rotation and sign-in", "description": "Synthetic VPN tunnel authentication fails after the gateway certificate update."},
            {"lane": "EXTERNAL_CUSTOMER", "service": "BILLING", "subject": "Duplicate billing invoice", "description": "Synthetic invoice appears twice in one billing cycle; avoid another payment attempt until verified."},
        ]
        results = []
        for item in queries:
            ticket = type("SyntheticIncidentQuery", (), {
                "lane": item["lane"], "language_code": "en", "subject": item["subject"],
                "description": item["description"], "approved_category": None,
                "approved_priority": None, "assigned_team": item["service"],
            })()
            retrieval = rag.retrieve(ticket=ticket, repository=knowledge, top_k=3)
            if not retrieval.hits:
                raise RuntimeError("isolated synthetic RAG retrieval returned no evidence")
            if any(hit.lane not in {item["lane"], None} and hit.visibility_scope != "SHARED_APPROVED" for hit in retrieval.hits):
                raise RuntimeError("lane isolation check failed")
            results.append({"lane": item["lane"], "service": item["service"],
                "retrieval_mode": retrieval.mode, "latency_ms": retrieval.latency_ms,
                "embedding_model": embedder.model_id, "embedding_revision": embedder.revision,
                "evidence": [{"document_id": hit.document_id, "document_version": hit.document_version,
                    "title": hit.title, "chunk_id": hit.chunk_id, "rank": hit.rank,
                    "score": hit.score, "retrieval_method": hit.retrieval_method} for hit in retrieval.hits]})
        return {"dataset": "synthetic-only", "database_path": str(base / "tickets.sqlite3"),
                "qdrant_path": str(base / "qdrant"), "registered_documents": registered,
                "results": results, "generation_used": False, "external_network_used": False}
    finally:
        session.close()
        rag.close()
        database.dispose()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--root", required=True)
    args = parser.parse_args()
    print(json.dumps(run(model_path=args.model_path, root=args.root), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
