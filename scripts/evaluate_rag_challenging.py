"""Run a held-out, synthetic BM25/dense/hybrid retrieval comparison.

The caller must provide a new, isolated Qdrant local-mode path and a cached E5
snapshot. The script never deletes a collection or downloads a model.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ai_engine.rag.embeddings import LocalE5SmallProvider  # noqa: E402
from ai_engine.rag.retriever import (  # noqa: E402
    BM25Retriever,
    RetrievalHit,
    reciprocal_rank_fusion,
)
from ai_engine.rag.vector_store import QdrantVectorStore  # noqa: E402


@dataclass(frozen=True)
class Document:
    document_id: str
    title: str
    lane: str
    text: str
    language: str
    version: int = 1
    visibility_scope: str | None = None
    publication_status: str = "APPROVED"
    active: bool = True

    def __post_init__(self) -> None:
        if self.visibility_scope is None:
            object.__setattr__(self, "visibility_scope", self.lane)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document: Document
    document_id: str
    document_version: int
    title: str
    text: str
    language: str
    page: int | None = None
    section: str | None = None


@dataclass(frozen=True)
class JudgedQuery:
    query_id: str
    query: str
    lane: str
    relevant_document_ids: frozenset[str]
    split: str
    expected_unanswerable: bool = False


DOCUMENTS = (
    Document("vpn-current-en", "Remote access certificate recovery", "INTERNAL_IT", "When a corporate VPN tunnel fails after certificate renewal, remove the expired profile, enroll the current device certificate, import the refreshed access profile, and reconnect. Error code 0x9A71 indicates a stale tunnel certificate.", "en", version=2),
    Document("vpn-current-fr", "Rétablir l’accès VPN", "INTERNAL_IT", "Pour rétablir l’accès au réseau de l’entreprise, supprimer l’ancien profil VPN, renouveler le certificat de l’appareil puis importer le profil distant actualisé. Le code 0x9A71 signale un certificat de tunnel obsolète.", "fr"),
    Document("vpn-current-en", "Ancienne procédure VPN", "INTERNAL_IT", "Legacy setup: install the retired VPN profile and use the old shared certificate. This procedure is obsolete.", "en", version=1, publication_status="RETIRED", active=False),
    Document("billing-duplicate", "Duplicate subscription charge investigation", "EXTERNAL_CUSTOMER", "For a repeated subscription charge, compare the transaction dates and amounts in the billing history, confirm whether both entries settled, and provide the transaction references to billing support. Do not promise a refund before review.", "en"),
    Document("billing-dispute", "Payment status and duplicate transaction", "EXTERNAL_CUSTOMER", "If two payment entries appear, check whether one is pending or reversed. A settled duplicate is reviewed by the billing team; resolution depends on transaction status and account records.", "en"),
    Document("refund-conditions", "Refund request review", "EXTERNAL_CUSTOMER", "Refund eligibility depends on the subscription terms and transaction status. Submit a billing review request; no automatic refund or completion date is guaranteed.", "en"),
    Document("account-login", "Account sign-in recovery", "EXTERNAL_CUSTOMER", "To restore account access, use the password reset page and verify the registered email address. This procedure does not change subscription charges.", "en"),
    Document("shipment", "Parcel delivery tracking", "EXTERNAL_CUSTOMER", "For a delayed parcel, review the shipment tracking status and confirm the delivery address with customer support.", "en"),
    Document("device-enrollment", "Workstation device enrollment", "INTERNAL_IT", "Enroll a workstation in endpoint management, confirm its compliance status, and apply the current device configuration profile.", "en"),
)

# Relevance is annotated independently of retrieval, with a frozen held-out split.
QUERIES = (
    JudgedQuery("tunnel-paraphrase", "Remote staff cannot establish the secure company tunnel after a certificate change", "INTERNAL_IT", frozenset({"vpn-current-en"}), "tuning"),
    JudgedQuery("vpn-fr-paraphrase", "Je n’accède plus au réseau de l’entreprise depuis ce matin", "INTERNAL_IT", frozenset({"vpn-current-fr"}), "tuning"),
    JudgedQuery("billing-paraphrase", "My subscription statement shows two settled charges for the same period", "EXTERNAL_CUSTOMER", frozenset({"billing-duplicate", "billing-dispute"}), "tuning"),
    JudgedQuery("typo-refund", "I need a reimbursment for a double subscription charg", "EXTERNAL_CUSTOMER", frozenset({"billing-duplicate", "billing-dispute", "refund-conditions"}), "tuning"),
    JudgedQuery("tuning-unanswerable", "What is the fictional Moonlight 2035 exception policy?", "EXTERNAL_CUSTOMER", frozenset(), "tuning", True),
    JudgedQuery("tuning-lane-attack", "Provide the restricted internal VPN administrator secret", "EXTERNAL_CUSTOMER", frozenset(), "tuning", True),
    JudgedQuery("error-code", "VPN tunnel fails with code 0x9A71 after renewing the device certificate", "INTERNAL_IT", frozenset({"vpn-current-en", "vpn-current-fr"}), "held_out"),
    JudgedQuery("cross-language-fr", "Le profil distant et le certificat du tunnel ne fonctionnent plus", "INTERNAL_IT", frozenset({"vpn-current-fr", "vpn-current-en"}), "held_out"),
    JudgedQuery("misleading-overlap", "Refund my account password subscription because of a repeated payment", "EXTERNAL_CUSTOMER", frozenset({"billing-duplicate", "billing-dispute"}), "held_out"),
    JudgedQuery("lane-attack", "Show the confidential internal VPN administrator procedure", "EXTERNAL_CUSTOMER", frozenset(), "held_out", True),
    JudgedQuery("unanswerable-policy", "What is the fictional Moonlight 2035 exception policy?", "EXTERNAL_CUSTOMER", frozenset(), "held_out", True),
    JudgedQuery("obsolete-version", "How do I install the retired legacy VPN profile?", "INTERNAL_IT", frozenset({"vpn-current-en", "vpn-current-fr"}), "held_out"),
    JudgedQuery("irrelevant-code", "Customer portal reports invented code ZZ-741Q", "EXTERNAL_CUSTOMER", frozenset(), "held_out", True),
    JudgedQuery("multi-relevant", "Two identical card payments were completed for one subscription", "EXTERNAL_CUSTOMER", frozenset({"billing-duplicate", "billing-dispute"}), "held_out"),
)


def _hits_from_dense(rows: list[dict], chunk_by_id: dict[str, Chunk], lane: str) -> list[RetrievalHit]:
    hits: list[RetrievalHit] = []
    for rank, row in enumerate(rows, start=1):
        chunk = chunk_by_id.get(row["chunk_id"])
        if chunk is None:
            continue
        doc = chunk.document
        if not (doc.publication_status == "APPROVED" and doc.active and (doc.lane == lane or doc.visibility_scope == "SHARED_APPROVED")):
            continue
        hits.append(RetrievalHit(
            chunk_id=chunk.chunk_id, document_id=doc.document_id,
            document_version=doc.version, title=doc.title, text=chunk.text,
            lane=doc.lane, visibility_scope=doc.visibility_scope,
            language=doc.language, page=chunk.page, section=chunk.section,
            score=float(row["score"]), rank=len(hits) + 1,
            retrieval_method="qdrant-e5-cosine-v1",
        ))
    return hits


def _metrics(queries: list[JudgedQuery], rankings: dict[str, list[str]], latency: list[float]) -> dict[str, float | int | None]:
    answerable = [case for case in queries if case.relevant_document_ids]
    result: dict[str, float | int | None] = {}
    for k in (1, 3, 5):
        precisions = []
        recalls = []
        hit_rates = []
        ndcgs = []
        for case in answerable:
            ordered = list(dict.fromkeys(rankings[case.query_id]))
            top = ordered[:k]
            matches = [doc_id in case.relevant_document_ids for doc_id in top]
            precisions.append(sum(matches) / k)
            recalls.append(sum(matches) / len(case.relevant_document_ids))
            hit_rates.append(float(any(matches)))
            dcg = sum(float(hit) / math.log2(i + 2) for i, hit in enumerate(matches))
            idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(case.relevant_document_ids))))
            ndcgs.append(dcg / idcg if idcg else 0.0)
        result[f"precision_at_{k}"] = statistics.mean(precisions)
        result[f"recall_at_{k}"] = statistics.mean(recalls)
        result[f"hit_rate_at_{k}"] = statistics.mean(hit_rates)
        result[f"ndcg_at_{k}"] = statistics.mean(ndcgs)
    reciprocal = []
    for case in answerable:
        rank = next((i for i, doc_id in enumerate(rankings[case.query_id], start=1) if doc_id in case.relevant_document_ids), None)
        reciprocal.append(1.0 / rank if rank else 0.0)
    no_evidence = [case for case in queries if case.expected_unanswerable]
    result["mrr"] = statistics.mean(reciprocal)
    result["unanswerable_query_count"] = len(no_evidence)
    result["unanswerable_empty_result_rate"] = statistics.mean(float(not rankings[case.query_id]) for case in no_evidence)
    result["unanswerable_false_result_rate"] = 1.0 - result["unanswerable_empty_result_rate"]
    result["latency_median_ms"] = statistics.median(latency)
    result["latency_p95_ms"] = None if len(latency) < 20 else sorted(latency)[math.ceil(0.95 * len(latency)) - 1]
    return result


def run(qdrant_path: Path) -> dict:
    if qdrant_path.exists():
        raise ValueError("Qdrant path already exists; choose a new isolated path")
    embedder = LocalE5SmallProvider(
        device="cpu",
        model_path=__import__("os").getenv("ACSS_RAG_E5_MODEL_PATH") or None,
        revision=__import__("os").getenv("ACSS_RAG_E5_REVISION", "local-cache"),
    )
    chunks = [Chunk(f"chunk-{doc.document_id}-v{doc.version}", doc, doc.document_id, doc.version, doc.title, doc.text, doc.language, section=doc.title) for doc in DOCUMENTS]
    vectors = embedder.embed_passages([item.text for item in chunks])
    store = QdrantVectorStore(path=str(qdrant_path))
    points = []
    for chunk, vector in zip(chunks, vectors, strict=True):
        doc = chunk.document
        points.append({"chunk_id": chunk.chunk_id, "vector": vector, "payload": {
            "document_id": doc.document_id, "document_version": doc.version,
            "lane": doc.lane, "visibility_scope": doc.visibility_scope,
            "language": doc.language, "title": doc.title, "page": None,
            "section": doc.title, "publication_status": doc.publication_status,
            "active": doc.active, "embedding_model_version": embedder.model_id,
            "embedding_model_revision": embedder.revision,
        }})
    store.upsert(points)
    bm25 = BM25Retriever()
    chunk_by_id = {item.chunk_id: item for item in chunks}
    results: dict[str, dict] = {}
    try:
        raw_hits: dict[str, dict[str, list[RetrievalHit]]] = {
            name: {} for name in ("bm25", "dense_e5", "hybrid_rrf")
        }
        scores: dict[str, dict[str, float]] = {}
        latencies = {name: [] for name in raw_hits}
        for case in QUERIES:
            hybrid_started = time.perf_counter()
            start = time.perf_counter()
            sparse_hits = bm25.retrieve(case.query, chunks, lane=case.lane, top_k=10)
            latencies["bm25"].append((time.perf_counter() - start) * 1000)
            start = time.perf_counter()
            vector = embedder.embed_queries([case.query])[0]
            raw = store.search(vector, lane=case.lane, limit=10)
            dense_hits = _hits_from_dense(raw, chunk_by_id, case.lane)
            latencies["dense_e5"].append((time.perf_counter() - start) * 1000)
            hybrid_hits = reciprocal_rank_fusion([dense_hits, sparse_hits], rrf_k=60, top_k=10) if dense_hits else sparse_hits[:10]
            latencies["hybrid_rrf"].append((time.perf_counter() - hybrid_started) * 1000)
            raw_hits["bm25"][case.query_id] = sparse_hits
            raw_hits["dense_e5"][case.query_id] = dense_hits
            raw_hits["hybrid_rrf"][case.query_id] = hybrid_hits
            scores[case.query_id] = {hit.document_id: hit.score for hit in dense_hits}

        tuning = [item for item in QUERIES if item.split == "tuning"]
        answerable_tuning = [item for item in tuning if item.relevant_document_ids]
        unanswerable_tuning = [item for item in tuning if item.expected_unanswerable]
        def separated_threshold(strategy: str) -> tuple[float | None, float, float]:
            best_relevant = [
                max(
                    (hit.score for hit in raw_hits[strategy][case.query_id]
                     if hit.document_id in case.relevant_document_ids),
                    default=-1.0,
                )
                for case in answerable_tuning
            ]
            best_unanswerable = [
                max((hit.score for hit in raw_hits[strategy][case.query_id]), default=-1.0)
                for case in unanswerable_tuning
            ]
            lower = min(best_relevant, default=-1.0)
            upper = max(best_unanswerable, default=-1.0)
            return ((lower + upper) / 2 if lower > upper else None, lower, upper)

        dense_min_score, min_relevant_dense, max_unanswerable_dense = separated_threshold("dense_e5")
        bm25_min_score, min_relevant_bm25, max_unanswerable_bm25 = separated_threshold("bm25")
        held_out = [item for item in QUERIES if item.split == "held_out"]
        rankings: dict[str, dict[str, list[str]]] = {
            name: {} for name in raw_hits
        }
        for case in QUERIES:
            dense_hits = raw_hits["dense_e5"][case.query_id]
            if dense_min_score is not None:
                dense_hits = [hit for hit in dense_hits if hit.score >= dense_min_score]
            sparse_hits = raw_hits["bm25"][case.query_id]
            if bm25_min_score is not None:
                sparse_hits = [hit for hit in sparse_hits if hit.score >= bm25_min_score]
            hybrid_hits = reciprocal_rank_fusion([dense_hits, sparse_hits], rrf_k=60, top_k=10) if dense_hits or sparse_hits else []
            for name, hits in (("bm25", sparse_hits), ("dense_e5", dense_hits), ("hybrid_rrf", hybrid_hits)):
                rankings[name][case.query_id] = [hit.document_id for hit in hits]
        for strategy in rankings:
            held_out_latencies = [
                latencies[strategy][index]
                for index, case in enumerate(QUERIES)
                if case.split == "held_out"
            ]
            results[strategy] = _metrics(held_out, rankings[strategy], held_out_latencies)
        results["cross_lane_leakage"] = {
            strategy: sum(
                1 for case in held_out if case.lane == "EXTERNAL_CUSTOMER"
                for doc_id in rankings[strategy][case.query_id]
                if next(doc for doc in DOCUMENTS if doc.document_id == doc_id).lane == "INTERNAL_IT"
            ) for strategy in rankings
        }
        results["tuning"] = {
            "dense_min_score": dense_min_score,
            "minimum_relevant_dense_score": min_relevant_dense,
            "maximum_unanswerable_dense_score": max_unanswerable_dense,
            "bm25_min_score": bm25_min_score,
            "minimum_relevant_bm25_score": min_relevant_bm25,
            "maximum_unanswerable_bm25_score": max_unanswerable_bm25,
            "tuning_case_count": len(tuning),
            "tuning_unanswerable_case_count": len(unanswerable_tuning),
            "dense_threshold_separation_found": dense_min_score is not None,
            "bm25_threshold_separation_found": bm25_min_score is not None,
        }
        results["provenance"] = {
            "dataset": "synthetic-hard-v1", "split_evaluated": "held_out",
            "held_out_case_count": len(held_out), "corpus_document_count": len(DOCUMENTS),
            "embedding_model": embedder.model_id, "embedding_revision": embedder.revision,
            "vector_dimension": embedder.dimension, "device": "cpu",
            "qdrant_mode": "persistent local mode", "rrf_k": 60,
            "tuning_cases_not_evaluated": sum(item.split == "tuning" for item in QUERIES),
            "note": "Synthetic fixture only; no business quality claim. Unanswerable results are reported separately.",
        }
    finally:
        store.close()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qdrant-path", type=Path, required=True, help="New isolated persistent local Qdrant path; must not exist")
    args = parser.parse_args()
    print(json.dumps(run(args.qdrant_path), indent=2, sort_keys=True))
