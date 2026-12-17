"""Run a deterministic retrieval-only benchmark on generated synthetic text."""

from __future__ import annotations

import json
import argparse
import os
from pathlib import Path
import sys
from sqlalchemy.engine import make_url

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.rag.retriever import BM25Retriever  # noqa: E402
from mlops.evaluation.rag_metrics import evaluate_retrieval  # noqa: E402


TOPICS = (
    ("vpn", "VPN access profile reset connection certificate"),
    ("billing", "invoice billing refund payment receipt account"),
    ("password", "password reset identity verification sign in"),
    ("laptop", "laptop device enrollment configuration update"),
    ("shipment", "shipment delivery tracking parcel address"),
    ("email", "email mailbox synchronization attachment quota"),
    ("wifi", "wireless wifi network connectivity access point"),
    ("subscription", "subscription renewal cancellation plan billing"),
    ("printer", "printer queue driver paper printing workstation"),
    ("portal", "customer portal authentication profile preferences"),
)


class SyntheticDocument:
    publication_status = "APPROVED"
    active = True
    visibility_scope = "EXTERNAL_CUSTOMER"
    lane = "EXTERNAL_CUSTOMER"

    def __init__(self, document_id: str, title: str):
        self.document_id = document_id
        self.version = 1
        self.title = title
        self.language = "en"


class SyntheticChunk:
    lane = "EXTERNAL_CUSTOMER"
    visibility_scope = "EXTERNAL_CUSTOMER"
    language = "en"
    page = None
    section = "Synthetic procedure"

    def __init__(self, chunk_id: str, document: SyntheticDocument, text: str):
        self.chunk_id = chunk_id
        self.document = document
        self.document_id = document.document_id
        self.document_version = 1
        self.title = document.title
        self.text = text


def run_benchmark() -> dict:
    """Evaluate 50 synthetic cases; no external data, service, or model is used."""
    chunks = []
    query_rows = []
    for topic, terms in TOPICS:
        for index in range(5):
            doc_id = f"synthetic-{topic}-{index}"
            title = f"Synthetic {topic} procedure {index}"
            chunk = SyntheticChunk(f"chunk-{doc_id}", SyntheticDocument(doc_id, title), f"{terms} workflow reference-{index}")
            chunks.append(chunk)
            query = f"How to resolve {terms} workflow reference-{index}?"
            query_rows.append((f"case-{topic}-{index}", query, doc_id))
    retriever = BM25Retriever()
    retrieved: dict[str, list[str]] = {}
    relevant: dict[str, set[str]] = {}
    for case_id, query, expected in query_rows:
        hits = retriever.retrieve(query, chunks, lane="EXTERNAL_CUSTOMER", top_k=3)
        retrieved[case_id] = [item.document_id for item in hits]
        relevant[case_id] = {expected}
    metrics = evaluate_retrieval(relevant, retrieved, k=3)
    return {
        "dataset_provenance": "synthetic",
        "dataset_version": "acss-rag-synthetic-v1",
        "query_count": len(query_rows),
        "document_count": len(chunks),
        "retrieval_method": "BM25 local lexical retrieval",
        "metrics": metrics,
        "limitations": ["synthetic fixtures do not represent ACSS documents", "dense retrieval, LLM generation, and semantic groundedness were not evaluated"],
    }


def log_to_explicit_local_store(result: dict, tracking_uri: str) -> str:
    """Log only aggregate synthetic results to an explicitly chosen existing SQLite store."""
    parsed = make_url(tracking_uri)
    if parsed.get_backend_name() != "sqlite" or not parsed.database or parsed.database == ":memory:":
        raise ValueError("RAG evaluation logging requires an explicit existing local SQLite store")
    database = Path(parsed.database).expanduser()
    if not database.is_absolute():
        database = (ROOT / database).resolve()
    if not database.is_file():
        raise ValueError("Refusing to create a new MLflow store; the specified database must already exist")
    os.environ["MLFLOW_TRACKING_URI"] = tracking_uri
    from mlops.mlflow.tracking import log_json_artifact, log_metrics, start_experiment_run
    artifact_result = dict(result)
    artifact_result["evaluation_case_count"] = artifact_result.pop("query_count")
    with start_experiment_run(
        "rag",
        run_name="synthetic-bm25-retrieval-v1",
        parameters={"retrieval_method": "bm25", "top_k": 3, "evaluation_case_count": result["query_count"], "document_count": result["document_count"]},
        tags={
            "acss.component": "rag",
            "acss.task": "retrieval",
            "acss.run.kind": "evaluation",
            "acss.dataset.provenance": "synthetic",
            "acss.dataset.version": result["dataset_version"],
            "acss.model.family": "BM25",
        },
    ) as run:
        log_metrics(result["metrics"])
        log_json_artifact(artifact_result, "evaluation/aggregate_metrics.json")
        return run.info.run_id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlflow-sqlite-uri", help="Optional explicit existing SQLite tracking URI; no remote store accepted")
    args = parser.parse_args()
    result = run_benchmark()
    if args.mlflow_sqlite_uri:
        result["mlflow_run_id"] = log_to_explicit_local_store(result, args.mlflow_sqlite_uri)
    print(json.dumps(result, indent=2, sort_keys=True))
