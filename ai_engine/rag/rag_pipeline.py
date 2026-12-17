"""Citation validation and bounded context assembly for RAG drafts."""

from __future__ import annotations

from dataclasses import dataclass

from ai_engine.rag.retriever import RetrievalHit


EVIDENCE_STATES = frozenset({"SUPPORTED", "PARTIALLY_SUPPORTED", "INSUFFICIENT_EVIDENCE", "INVALID_CITATIONS", "GENERATION_UNAVAILABLE"})
ABSTENTION_TEXT = "The available knowledge base does not provide enough verified evidence. Please review or clarify this request."
VALIDATION_CODES = frozenset({"INVALID_SCHEMA", "INVALID_JSON", "INVALID_PROVIDER_ENVELOPE", "OUTPUT_TRUNCATED", "UNKNOWN_SOURCE_ID", "QUOTE_NOT_FOUND", "UNAUTHORIZED_SOURCE", "INVALID_BOILERPLATE", "ANSWER_WITHOUT_CLAIMS", "ABSTAIN_WITH_CLAIMS"})


@dataclass(frozen=True)
class VerifiedCitation:
    source_id: str
    document_id: str
    document_title: str
    document_version: int
    chunk_id: str
    page: int | None
    section: str | None
    excerpt: str


def build_evidence_context(hits: list[RetrievalHit], *, max_tokens: int = 1800) -> list[dict]:
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    selected: list[dict] = []
    used = 0
    for index, hit in enumerate(hits, start=1):
        text = hit.text.strip()
        tokens = text.split()
        remaining = max_tokens - used
        if remaining <= 0:
            break
        if len(tokens) > remaining:
            text = " ".join(tokens[:remaining])
        selected.append({"source_id": f"S{index}", "chunk_id": hit.chunk_id, "document_id": hit.document_id, "document_version": hit.document_version, "title": hit.title, "page": hit.page, "section": hit.section, "text": text})
        used += len(text.split())
    return selected


class StructuredDraftValidationError(ValueError):
    """Safe validation code; never carries model output or source text."""

    def __init__(self, code: str):
        self.code = code if code in VALIDATION_CODES else "INVALID_SCHEMA"
        super().__init__(self.code)


def verify_structured_response(
    raw: dict,
    evidence_by_source: dict[str, tuple[RetrievalHit, str]],
    *,
    lane: str,
    language: str | None,
) -> tuple[str, str, list[VerifiedCitation], list[str], str | None]:
    """Validate claim-level exact quotes and resolve opaque IDs to stable provenance."""
    from ai_engine.rag.prompt_templates import CLOSINGS, OPENINGS

    required = {"answer_status", "opening", "claims", "suggested_next_steps", "closing", "escalation_reason"}
    if not isinstance(raw, dict) or set(raw) != required:
        raise StructuredDraftValidationError("INVALID_SCHEMA")
    lang = (language or "en").split("-", maxsplit=1)[0].casefold()
    if not isinstance(raw["opening"], str) or not isinstance(raw["closing"], str):
        raise StructuredDraftValidationError("INVALID_BOILERPLATE")
    if raw["opening"] not in OPENINGS.get(lang, OPENINGS["en"]) or raw["closing"] not in CLOSINGS.get(lang, CLOSINGS["en"]):
        raise StructuredDraftValidationError("INVALID_BOILERPLATE")
    if not isinstance(raw["answer_status"], str) or raw["answer_status"] not in {"ANSWER", "ABSTAIN"}:
        raise StructuredDraftValidationError("INVALID_SCHEMA")
    claims = raw["claims"]
    steps = raw["suggested_next_steps"]
    if not isinstance(claims, list) or not isinstance(steps, list) or len(claims) > 8 or len(steps) > 5:
        raise StructuredDraftValidationError("INVALID_SCHEMA")
    if raw["escalation_reason"] is not None and (not isinstance(raw["escalation_reason"], str) or len(raw["escalation_reason"]) > 500):
        raise StructuredDraftValidationError("INVALID_SCHEMA")
    if raw["answer_status"] == "ABSTAIN":
        if claims or steps or not (raw["escalation_reason"] or "").strip():
            raise StructuredDraftValidationError("ABSTAIN_WITH_CLAIMS")
        return "INSUFFICIENT_EVIDENCE", "", [], [], raw["escalation_reason"].strip()
    if not claims:
        raise StructuredDraftValidationError("ANSWER_WITHOUT_CLAIMS")

    citations: list[VerifiedCitation] = []
    rendered: list[str] = []
    rendered_steps: list[str] = []
    for collection, target in ((claims, rendered), (steps, rendered_steps)):
        for statement in collection:
            if not isinstance(statement, dict) or set(statement) != {"text", "evidence"}:
                raise StructuredDraftValidationError("INVALID_SCHEMA")
            text = statement["text"]
            evidence = statement["evidence"]
            if not isinstance(text, str) or not text.strip() or len(text) > 1200:
                raise StructuredDraftValidationError("INVALID_SCHEMA")
            if not isinstance(evidence, list) or not 1 <= len(evidence) <= 3:
                raise StructuredDraftValidationError("INVALID_SCHEMA")
            for item in evidence:
                if not isinstance(item, dict) or set(item) != {"source_id", "quote"}:
                    raise StructuredDraftValidationError("INVALID_SCHEMA")
                source_id, quote = item["source_id"], item["quote"]
                if not isinstance(source_id, str) or source_id not in evidence_by_source:
                    raise StructuredDraftValidationError("UNKNOWN_SOURCE_ID")
                hit, visible_text = evidence_by_source[source_id]
                if hit.visibility_scope != "SHARED_APPROVED" and hit.lane != lane:
                    raise StructuredDraftValidationError("UNAUTHORIZED_SOURCE")
                if not isinstance(quote, str) or not quote.strip() or quote not in visible_text:
                    raise StructuredDraftValidationError("QUOTE_NOT_FOUND")
                citations.append(VerifiedCitation(hit.document_id, hit.document_id, hit.title, hit.document_version, hit.chunk_id, hit.page, hit.section, quote))
            target.append(text.strip())
    opening = raw["opening"].strip()
    closing = raw["closing"].strip()
    sections = ([opening] if opening else []) + rendered + rendered_steps + ([closing] if closing else [])
    return "PARTIALLY_SUPPORTED", "\n\n".join(sections), citations, rendered_steps, None


def verify_citations(raw_citations: list, retrieved: list[RetrievalHit], *, lane: str) -> tuple[str, list[VerifiedCitation]]:
    allowed = {hit.chunk_id: hit for hit in retrieved if hit.visibility_scope == "SHARED_APPROVED" or hit.lane == lane}
    if not raw_citations:
        return "INVALID_CITATIONS", []
    citations: list[VerifiedCitation] = []
    for item in raw_citations:
        if not isinstance(item, dict) or not isinstance(item.get("chunk_id"), str) or not isinstance(item.get("quote"), str):
            return "INVALID_CITATIONS", []
        hit = allowed.get(item["chunk_id"])
        quote = item["quote"].strip()
        if hit is None or not quote or quote not in hit.text:
            return "INVALID_CITATIONS", []
        citations.append(VerifiedCitation(hit.document_id, hit.document_id, hit.title, hit.document_version, hit.chunk_id, hit.page, hit.section, quote))
    # Exact quote resolution verifies citation existence only, not semantic entailment.
    return "PARTIALLY_SUPPORTED", citations
