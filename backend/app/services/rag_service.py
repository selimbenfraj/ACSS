"""Ticket-scoped RAG orchestration with fail-explicit optional local providers."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import time
import math

from ai_engine.classification.pii.anonymizer import PIIAnonymizer
from ai_engine.rag.embeddings import EmbeddingUnavailable, LocalE5SmallProvider
from ai_engine.rag.generator import GenerationOutputError, GenerationUnavailable, OllamaGenerator
from ai_engine.rag.prompt_templates import PROMPT_VERSION, build_prompt, prompt_fingerprint, quote_options
from ai_engine.rag.rag_pipeline import (
    ABSTENTION_TEXT,
    StructuredDraftValidationError,
    build_evidence_context,
    verify_structured_response,
)
from ai_engine.rag.retriever import BM25Retriever, RetrievalHit, reciprocal_rank_fusion
from ai_engine.rag.vector_store import COLLECTION_CONFIG_VERSION, QdrantVectorStore, VectorStoreUnavailable
from backend.app.monitoring.rag_metrics import rag_metrics
from backend.app.repositories.knowledge_repository import KnowledgeRepository
from backend.app.schemas.rag import EvidenceResponse


RETRIEVAL_CONFIG_VERSION = "acss-bm25-e5-rrf-v1"
RETRIEVAL_THRESHOLD_CONFIG_VERSION = "acss-synthetic-hard-threshold-v1"
DEFAULT_MIN_DENSE_SCORE = 0.8227535135931512
DEFAULT_MIN_BM25_SCORE = 1.6232077537184555
MAX_RETRIEVAL_CONTEXT_WORDS = 1800
MAX_DRAFT_CHARS = 10_000
DEFAULT_REQUEST_DEADLINE_SECONDS = 300.0


def _read_score_threshold(name: str, default: float, *, lower: float, upper: float) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{name} must be numeric") from None
    if not math.isfinite(value) or not lower <= value <= upper:
        raise ValueError(f"{name} is outside the supported range")
    return value


@dataclass(frozen=True)
class RetrievalResult:
    lane: str
    language: str | None
    hits: list[RetrievalHit]
    mode: str
    unavailable: list[str]
    latency_ms: float


@dataclass(frozen=True)
class DraftResult:
    draft: object
    evidence: list[EvidenceResponse]


class RagService:
    """One process-level provider lifecycle, with no model or network fallback."""

    def __init__(self, *, embedder=None, vector_store=None, generator=None) -> None:
        self.embedder = embedder if embedder is not None else LocalE5SmallProvider(
            device=os.getenv("ACSS_RAG_DEVICE", "cpu"),
            model_path=os.getenv("ACSS_RAG_E5_MODEL_PATH") or None,
            revision=os.getenv("ACSS_RAG_E5_REVISION", "local-cache"),
        )
        self.vector_store = vector_store if vector_store is not None else QdrantVectorStore(
            url=os.getenv("ACSS_QDRANT_URL", "http://127.0.0.1:6333"),
            path=os.getenv("ACSS_QDRANT_LOCAL_PATH") or None,
        )
        self.generator = generator if generator is not None else OllamaGenerator()
        self.sparse = BM25Retriever()
        self.anonymizer = PIIAnonymizer()
        self.min_dense_score = _read_score_threshold(
            "ACSS_RAG_MIN_DENSE_SCORE", DEFAULT_MIN_DENSE_SCORE, lower=-1.0, upper=1.0
        )
        self.min_bm25_score = _read_score_threshold(
            "ACSS_RAG_MIN_BM25_SCORE", DEFAULT_MIN_BM25_SCORE, lower=0.0, upper=100_000.0
        )
        self.request_deadline_seconds = _read_score_threshold(
            "ACSS_RAG_REQUEST_DEADLINE_SECONDS", DEFAULT_REQUEST_DEADLINE_SECONDS, lower=1.0, upper=600.0
        )
        raw_retries = os.getenv("ACSS_RAG_CORRECTION_RETRIES", "1").strip()
        if raw_retries not in {"0", "1"}:
            raise ValueError("ACSS_RAG_CORRECTION_RETRIES must be 0 or 1")
        self.correction_retries = int(raw_retries)

    def close(self) -> None:
        close = getattr(self.vector_store, "close", None)
        if callable(close):
            close()

    def ingest_dense(self, repository: KnowledgeRepository, row_id: str) -> str:
        repository.get_document(row_id)
        chunks = repository.chunks_for_document(row_id)
        if not chunks:
            return "UNAVAILABLE"
        try:
            vectors = self.embedder.embed_passages([chunk.text for chunk in chunks])
            points = []
            for chunk, vector in zip(chunks, vectors, strict=True):
                doc = chunk.document
                points.append({
                    "chunk_id": chunk.chunk_id,
                    "vector": vector,
                    "payload": {
                        "document_id": doc.document_id,
                        "document_version": doc.version,
                        "lane": doc.lane,
                        "visibility_scope": doc.visibility_scope,
                        "language": doc.language,
                        "title": doc.title,
                        "page": chunk.page,
                        "section": chunk.section,
                        "publication_status": doc.publication_status,
                        "active": doc.active,
                        "embedding_model_version": self.embedder.model_id,
                        "embedding_model_revision": self.embedder.revision,
                        "chunking_config_version": chunk.chunking_config_version,
                    },
                })
            self.vector_store.upsert(points)
        except EmbeddingUnavailable:
            repository.set_dense_status(row_id, "UNAVAILABLE")
            return "UNAVAILABLE"
        except (VectorStoreUnavailable, ValueError):
            repository.set_dense_status(row_id, "FAILED")
            return "FAILED"
        repository.set_dense_status(row_id, "INDEXED", embedding_model=self.embedder.model_id)
        return "INDEXED"

    def sync_publication(self, repository: KnowledgeRepository, row_id: str) -> None:
        record = repository.get_document(row_id)
        if record.dense_index_status == "INDEXED":
            try:
                self.vector_store.update_document_status(record.document_id, record.version, publication_status=record.publication_status, active=record.active)
            except VectorStoreUnavailable:
                repository.set_dense_status(row_id, "FAILED")

    def retrieve(self, *, ticket, repository: KnowledgeRepository, top_k: int = 5) -> RetrievalResult:
        started = time.perf_counter()
        lane = ticket.lane
        language = ticket.language_code
        query = self.anonymizer.anonymize_text(f"{ticket.subject}\n{ticket.description}")
        if ticket.approved_category:
            query += f"\nApproved category: {ticket.approved_category}"
        if ticket.approved_priority:
            query += f"\nApproved priority: {ticket.approved_priority}"
        if ticket.assigned_team:
            query += f"\nAssigned team: {ticket.assigned_team}"
        allowed_chunks = repository.authorized_chunks(lane)
        sparse_hits = [
            hit for hit in self.sparse.retrieve(query, allowed_chunks, lane=lane, top_k=max(top_k * 4, 10))
            if hit.score >= self.min_bm25_score
        ]
        dense_hits: list[RetrievalHit] = []
        unavailable: list[str] = []
        try:
            vector = self.embedder.embed_queries([query])[0]
            raw_dense = self.vector_store.search(vector, lane=lane, limit=max(top_k * 4, 10))
            allowed_by_id = {chunk.chunk_id: chunk for chunk in allowed_chunks}
            for rank, item in enumerate(raw_dense, start=1):
                chunk = allowed_by_id.get(item["chunk_id"])
                if chunk is None:
                    continue
                dense_hits.append(RetrievalHit(
                    chunk_id=chunk.chunk_id, document_id=chunk.document_id,
                    document_version=chunk.document_version, title=chunk.title,
                    text=chunk.text, lane=chunk.lane, visibility_scope=chunk.visibility_scope,
                    language=chunk.language, page=chunk.page, section=chunk.section,
                    score=float(item["score"]), rank=rank, retrieval_method="qdrant-e5-cosine-v1",
                ))
            dense_hits = [hit for hit in dense_hits if hit.score >= self.min_dense_score]
        except EmbeddingUnavailable:
            unavailable.append("multilingual_embeddings")
        except VectorStoreUnavailable:
            unavailable.append("qdrant_dense_retrieval")
        if dense_hits:
            hits = reciprocal_rank_fusion([dense_hits, sparse_hits], rrf_k=60, top_k=top_k)
            mode = "hybrid_rrf"
        else:
            hits = sparse_hits[:top_k]
            mode = "bm25_only"
        elapsed = (time.perf_counter() - started) * 1000.0
        rag_metrics.record("retrieval", duration_ms=elapsed)
        if not hits:
            rag_metrics.record("empty_retrieval")
        return RetrievalResult(lane, language, hits, mode, unavailable, elapsed)

    def draft(self, *, ticket, repository: KnowledgeRepository, top_k: int = 5) -> DraftResult:
        started = time.perf_counter()
        deadline = started + self.request_deadline_seconds
        retrieval = self.retrieve(ticket=ticket, repository=repository, top_k=top_k)
        evidence = [
            EvidenceResponse(
                chunk_id=hit.chunk_id, document_id=hit.document_id,
                document_version=hit.document_version, title=hit.title,
                page=hit.page, section=hit.section, excerpt=hit.text,
                score=hit.score, rank=hit.rank, retrieval_method=hit.retrieval_method,
            ) for hit in retrieval.hits
        ]
        provenance = {
            "retrieval_config_version": RETRIEVAL_CONFIG_VERSION,
            "retrieval_threshold_config_version": RETRIEVAL_THRESHOLD_CONFIG_VERSION,
            "retrieval_mode": retrieval.mode,
            "embedding_model": getattr(self.embedder, "model_id", None) if retrieval.mode == "hybrid_rrf" else None,
            "embedding_model_revision": getattr(self.embedder, "revision", None) if retrieval.mode == "hybrid_rrf" else None,
            "vector_collection_config": COLLECTION_CONFIG_VERSION if retrieval.mode == "hybrid_rrf" else None,
            "prompt_version": PROMPT_VERSION,
            "prompt_fingerprint": prompt_fingerprint(),
            "llm_provider": getattr(self.generator, "provider", None),
            "llm_model": getattr(self.generator, "model", None),
            "llm_model_digest": getattr(self.generator, "model_digest", None),
            "knowledge_chunk_ids": [hit.chunk_id for hit in retrieval.hits],
            "language": retrieval.language,
            "scope_lane": retrieval.lane,
            "min_dense_score": self.min_dense_score,
            "min_bm25_score": self.min_bm25_score,
            "unavailable_capabilities": retrieval.unavailable,
        }
        citations: list[dict] = []
        draft_text: str | None = None
        escalation: str | None = None
        next_steps: list[str] = []
        attempts = 0
        retry_outcome = "NOT_NEEDED"
        validation_codes: list[str] = []
        output_diagnostics: list[dict] = []
        if not retrieval.hits:
            state = "INSUFFICIENT_EVIDENCE"
            draft_text = ABSTENTION_TEXT
            escalation = "No published evidence was found in the ticket's authorized knowledge scope."
            rag_metrics.record("insufficient_evidence")
        else:
            context = build_evidence_context(retrieval.hits, max_tokens=MAX_RETRIEVAL_CONTEXT_WORDS)
            hits_by_chunk = {hit.chunk_id: hit for hit in retrieval.hits}
            evidence_by_source = {
                item["source_id"]: (hits_by_chunk[item["chunk_id"]], item["text"])
                for item in context
            }
            generation_started = time.perf_counter()
            try:
                source_ids = list(evidence_by_source)
                allowed_quotes = {
                    source_id: quote_options(visible_text)
                    for source_id, (_hit, visible_text) in evidence_by_source.items()
                }
                correction_error = None
                generated = None
                for attempt in range(self.correction_retries + 1):
                    remaining = deadline - time.perf_counter()
                    if remaining < 1.0:
                        raise GenerationUnavailable("Local generation deadline expired")
                    current_prompt = build_prompt(
                        ticket={
                            "subject": self.anonymizer.anonymize_text(ticket.subject),
                            "description": self.anonymizer.anonymize_text(ticket.description),
                            "lane": ticket.lane,
                            "language": ticket.language_code,
                            "category": ticket.approved_category,
                            "priority": ticket.approved_priority,
                            "routing": ticket.assigned_team,
                        },
                        evidence=context,
                        language=ticket.language_code,
                        correction_error=correction_error,
                    )
                    attempts += 1
                    try:
                        try:
                            generated = self.generator.generate(
                                current_prompt,
                                allowed_source_ids=source_ids,
                                allowed_quotes=allowed_quotes,
                                language=ticket.language_code,
                                timeout_seconds=min(remaining, self.request_deadline_seconds),
                            )
                        finally:
                            provenance["llm_model_digest"] = getattr(self.generator, "model_digest", None)
                        for target, source in (
                            ("model_load_ms", "model_load_ms"),
                            ("prompt_eval_ms", "prompt_eval_ms"),
                            ("generation_ms", "generation_ms"),
                            ("provider_total_ms", "provider_total_ms"),
                        ):
                            value = getattr(generated, source, None)
                            if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                                provenance[target] = float(value)
                        state, answer, verified, next_steps, abstain_reason = verify_structured_response(
                            generated.response, evidence_by_source, lane=ticket.lane,
                            language=ticket.language_code,
                        )
                        if state == "INSUFFICIENT_EVIDENCE":
                            draft_text = ABSTENTION_TEXT
                            escalation = "The generated response abstained because the available evidence was insufficient."
                        else:
                            draft_text = answer
                            if not draft_text.strip() or len(draft_text) > MAX_DRAFT_CHARS:
                                raise StructuredDraftValidationError("INVALID_SCHEMA")
                            citations = [asdict(item) for item in verified]
                        if attempt:
                            retry_outcome = "SUCCEEDED"
                        break
                    except (GenerationOutputError, StructuredDraftValidationError) as exc:
                        code = exc.code
                        validation_codes.append(code)
                        if isinstance(exc, GenerationOutputError) and exc.diagnostics:
                            output_diagnostics.append(dict(exc.diagnostics))
                        if attempt >= self.correction_retries:
                            state = "INVALID_CITATIONS"
                            retry_outcome = "FAILED" if attempt else "NOT_ATTEMPTED"
                            break
                        correction_error = code
                        retry_outcome = "ATTEMPTED"
                        rag_metrics.record("generation_retry")
                if state == "INVALID_CITATIONS":
                    escalation = "The generated draft did not provide verifiable citations; an agent must prepare the response."
                    rag_metrics.record("citation_failure")
                if state == "INSUFFICIENT_EVIDENCE":
                    rag_metrics.record("insufficient_evidence")
            except GenerationUnavailable:
                # The generator resolves the installed model digest before the
                # request; preserve it even when inference times out or fails.
                provenance["llm_model_digest"] = getattr(self.generator, "model_digest", None)
                state = "GENERATION_UNAVAILABLE"
                escalation = "Local response generation is unavailable; retrieved evidence is available for the agent."
                rag_metrics.record("generation_failure", duration_ms=(time.perf_counter() - generation_started) * 1000.0)
            else:
                rag_metrics.record("generation", duration_ms=(time.perf_counter() - generation_started) * 1000.0)
            provenance["generation_total_ms"] = (time.perf_counter() - generation_started) * 1000.0
            provenance["generation_attempts"] = attempts
            provenance["generation_retry_outcome"] = retry_outcome
            provenance["generation_validation_codes"] = validation_codes
            provenance["generation_output_diagnostics"] = output_diagnostics
        elapsed = (time.perf_counter() - started) * 1000.0
        if state in {"INSUFFICIENT_EVIDENCE", "GENERATION_UNAVAILABLE", "INVALID_CITATIONS"}:
            draft_text = draft_text if state == "INSUFFICIENT_EVIDENCE" else None
        draft = repository.create_draft(
            ticket_id=ticket.id, draft_text=draft_text, evidence_status=state,
            citations=citations, retrieved_chunk_ids=[hit.chunk_id for hit in retrieval.hits],
            retrieved_evidence=[item.model_dump(mode="json") for item in evidence],
            provenance=provenance, latency_ms=elapsed,
            escalation_reason=escalation, suggested_next_steps=next_steps,
        )
        return DraftResult(draft, evidence)
