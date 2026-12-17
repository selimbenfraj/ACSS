"""Persistence operations for versioned, lane-scoped knowledge and RAG drafts."""

from __future__ import annotations

from hashlib import sha256
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session, selectinload

from backend.app.models.knowledge_document import KnowledgeChunk, KnowledgeDocument, RAGDraft, RAGReview
from backend.app.models.ticket import Ticket


class KnowledgeNotFound(LookupError):
    pass


class KnowledgeConflict(RuntimeError):
    pass


class KnowledgeRepository:
    def __init__(self, session: Session) -> None:
        self.session = session

    def register_document(
        self, *, title: str, filename: str, source_type: str, content: str,
        lane: str | None, visibility_scope: str, language: str | None,
        document_id: str | None = None, source_ref: str | None = None,
        shared_approval_ref: str | None = None, extracted_sections: list[dict] | None = None,
        content_fingerprint: str | None = None,
    ) -> tuple[KnowledgeDocument, bool]:
        if visibility_scope not in {"INTERNAL_IT", "EXTERNAL_CUSTOMER", "SHARED_APPROVED"}:
            raise ValueError("unsupported knowledge visibility scope")
        if visibility_scope == "SHARED_APPROVED":
            if lane is not None or not shared_approval_ref or not shared_approval_ref.strip():
                raise ValueError("shared documents require explicit approval and no single lane")
        elif lane != visibility_scope:
            raise ValueError("document lane must equal its visibility scope")
        if not content.strip():
            raise ValueError("document contains no extractable text")
        fingerprint = content_fingerprint or sha256(content.encode("utf-8")).hexdigest()
        logical_id = document_id or str(uuid5(NAMESPACE_URL, f"acss-knowledge:{visibility_scope}:{fingerprint}"))
        duplicate = self.session.scalar(
            select(KnowledgeDocument).where(
                KnowledgeDocument.document_id == logical_id,
                KnowledgeDocument.content_fingerprint == fingerprint,
            )
        )
        if duplicate is not None:
            same_metadata = all((
                duplicate.title == title,
                duplicate.filename == filename,
                duplicate.source_type == source_type,
                duplicate.lane == lane,
                duplicate.visibility_scope == visibility_scope,
                duplicate.language == language,
                duplicate.shared_approval_ref == shared_approval_ref,
            ))
            if same_metadata:
                return duplicate, False
        current = self.session.scalar(
            select(KnowledgeDocument.version)
            .where(KnowledgeDocument.document_id == logical_id)
            .order_by(KnowledgeDocument.version.desc()).limit(1)
        )
        record = KnowledgeDocument(
            document_id=logical_id, version=(current or 0) + 1, title=title,
            filename=filename, source_type=source_type, source_ref=source_ref,
            lane=lane, visibility_scope=visibility_scope, language=language,
            content_fingerprint=fingerprint, content=content,
            extracted_sections=extracted_sections or [{"text": content, "page": None, "section": None}],
            shared_approval_ref=shared_approval_ref,
        )
        self.session.add(record)
        self.session.commit()
        self.session.refresh(record)
        return record, True

    def get_document(self, row_id: str) -> KnowledgeDocument:
        record = self.session.scalar(
            select(KnowledgeDocument).options(selectinload(KnowledgeDocument.chunks))
            .where(KnowledgeDocument.row_id == row_id)
        )
        if record is None:
            raise KnowledgeNotFound("Knowledge document was not found")
        return record

    def update_draft_metadata(self, row_id: str, *, title: str | None, language: str | None) -> KnowledgeDocument:
        record = self.get_document(row_id)
        if record.active or record.publication_status != "DRAFT" or record.ingestion_status == "SUCCEEDED":
            raise KnowledgeConflict("Published or ingested metadata is immutable; register a new document version")
        if title is not None:
            if not title.strip():
                raise ValueError("document title must not be empty")
            record.title = title.strip()
        if language is not None:
            record.language = language
        self.session.commit()
        return self.get_document(row_id)

    def list_documents(self, *, page: int = 1, page_size: int = 50) -> tuple[list[KnowledgeDocument], int]:
        if page < 1 or not 1 <= page_size <= 100:
            raise ValueError("invalid knowledge document pagination")
        total = self.session.scalar(select(func.count()).select_from(KnowledgeDocument)) or 0
        rows = list(self.session.scalars(
            select(KnowledgeDocument).order_by(KnowledgeDocument.created_at.desc())
            .offset((page - 1) * page_size).limit(page_size)
        ))
        return rows, total

    def ingest_document(self, row_id: str, *, chunk_size: int = 400, overlap: int = 60) -> KnowledgeDocument:
        from ai_engine.rag.chunker import chunk_sections, chunking_config_version
        record = self.get_document(row_id)
        config_version = chunking_config_version(chunk_size, overlap)
        try:
            from ai_engine.rag.document_loader import ExtractedSection
            sections = [ExtractedSection(**item) for item in record.extracted_sections]
            chunks = chunk_sections(sections, document_id=record.document_id, version=record.version, target_tokens=chunk_size, overlap_tokens=overlap)
            if not chunks:
                raise ValueError("document contains no chunkable text")
            # Chunk IDs are deterministic. Replace only after the new full set
            # has been constructed successfully inside this transaction.
            self.session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.document_row_id == record.row_id))
            for item in chunks:
                self.session.add(KnowledgeChunk(
                    chunk_id=item.chunk_id, document_row_id=record.row_id,
                    document_id=record.document_id, document_version=record.version,
                    ordinal=item.ordinal, text=item.text, page=item.page, section=item.section,
                    lane=record.lane, visibility_scope=record.visibility_scope,
                    language=record.language, title=record.title,
                    publication_status="DRAFT", active=False,
                    embedding_model_id=None, chunking_config_version=config_version,
                ))
            record.chunk_count = len(chunks)
            record.ingestion_status = "SUCCEEDED"
            record.index_status = "BM25_READY"
            record.indexing_config_version = config_version
            self.session.commit()
        except Exception:
            self.session.rollback()
            record = self.get_document(row_id)
            record.ingestion_status = "FAILED"
            record.index_status = "FAILED"
            # Preserve any last-known chunks on failed reindex. They remain
            # governed by the document's approval/active flags.
            self.session.commit()
            raise
        return self.get_document(row_id)

    def publish_document(self, row_id: str, *, shared_approval_ref: str | None = None) -> KnowledgeDocument:
        record = self.get_document(row_id)
        if record.ingestion_status != "SUCCEEDED" or record.index_status != "BM25_READY" or record.chunk_count < 1:
            raise KnowledgeConflict("Document ingestion is incomplete")
        if record.visibility_scope == "SHARED_APPROVED":
            if not shared_approval_ref or shared_approval_ref != record.shared_approval_ref:
                raise KnowledgeConflict("Shared publication requires the recorded approval reference")
        previous = list(self.session.scalars(
            select(KnowledgeDocument).where(
                KnowledgeDocument.document_id == record.document_id,
                KnowledgeDocument.row_id != record.row_id,
                KnowledgeDocument.active.is_(True),
            )
        ))
        for old in previous:
            old.active = False
            old.publication_status = "RETIRED"
            self.session.execute(update(KnowledgeChunk).where(KnowledgeChunk.document_row_id == old.row_id).values(active=False, publication_status="RETIRED"))
        record.publication_status = "APPROVED"
        record.active = True
        self.session.execute(update(KnowledgeChunk).where(KnowledgeChunk.document_row_id == record.row_id).values(active=True, publication_status="APPROVED"))
        self.session.commit()
        return self.get_document(row_id)

    def previously_active_versions(self, row_id: str) -> list[str]:
        """Return active sibling row IDs so external vector metadata can be retired."""
        record = self.get_document(row_id)
        return list(self.session.scalars(
            select(KnowledgeDocument.row_id).where(
                KnowledgeDocument.document_id == record.document_id,
                KnowledgeDocument.row_id != record.row_id,
                KnowledgeDocument.active.is_(True),
            )
        ))

    def deactivate_document(self, row_id: str) -> KnowledgeDocument:
        record = self.get_document(row_id)
        record.active = False
        record.publication_status = "RETIRED"
        self.session.execute(update(KnowledgeChunk).where(KnowledgeChunk.document_row_id == row_id).values(active=False, publication_status="RETIRED"))
        self.session.commit()
        return self.get_document(row_id)

    def authorized_chunks(self, lane: str) -> list[KnowledgeChunk]:
        """Apply lane/publication filters in SQL before content enters retrieval."""
        if lane not in {"INTERNAL_IT", "EXTERNAL_CUSTOMER"}:
            raise ValueError("unsupported ticket lane")
        return list(self.session.scalars(
            select(KnowledgeChunk).join(KnowledgeDocument, KnowledgeChunk.document_row_id == KnowledgeDocument.row_id)
            .options(selectinload(KnowledgeChunk.document))
            .where(
                KnowledgeDocument.active.is_(True),
                KnowledgeDocument.publication_status == "APPROVED",
                KnowledgeChunk.active.is_(True),
                KnowledgeChunk.publication_status == "APPROVED",
                ((KnowledgeDocument.visibility_scope == "SHARED_APPROVED") | (KnowledgeDocument.lane == lane)),
            )
        ))

    def chunks_for_document(self, row_id: str) -> list[KnowledgeChunk]:
        return list(self.session.scalars(select(KnowledgeChunk).options(selectinload(KnowledgeChunk.document)).where(KnowledgeChunk.document_row_id == row_id).order_by(KnowledgeChunk.ordinal)))

    def set_dense_status(self, row_id: str, status: str, *, embedding_model: str | None = None) -> KnowledgeDocument:
        if status not in {"UNAVAILABLE", "INDEXED", "FAILED"}:
            raise ValueError("unsupported dense index status")
        record = self.get_document(row_id)
        record.dense_index_status = status
        record.embedding_model_id = embedding_model
        self.session.commit()
        return self.get_document(row_id)

    def create_draft(self, *, ticket_id: str, draft_text: str | None, evidence_status: str, citations: list[dict], retrieved_chunk_ids: list[str], retrieved_evidence: list[dict], provenance: dict, latency_ms: float, escalation_reason: str | None = None, suggested_next_steps: list[str] | None = None) -> RAGDraft:
        ticket = self.session.get(Ticket, ticket_id)
        if ticket is None:
            raise KnowledgeNotFound("Ticket was not found")
        draft = RAGDraft(
            ticket_id=ticket_id, draft_text=draft_text, evidence_status=evidence_status,
            citations=citations, retrieved_chunk_ids=retrieved_chunk_ids,
            retrieved_evidence=retrieved_evidence,
            provenance=provenance, escalation_reason=escalation_reason,
            suggested_next_steps=suggested_next_steps or [], requires_human_review=True,
            status="DRAFT", latency_ms=latency_ms,
        )
        self.session.add(draft)
        self.session.commit()
        self.session.refresh(draft)
        return draft

    def list_drafts(self, ticket_id: str) -> list[RAGDraft]:
        if self.session.get(Ticket, ticket_id) is None:
            raise KnowledgeNotFound("Ticket was not found")
        return list(self.session.scalars(select(RAGDraft).where(RAGDraft.ticket_id == ticket_id).order_by(RAGDraft.created_at.desc())))

    def get_draft(self, ticket_id: str, draft_id: str) -> RAGDraft:
        record = self.session.scalar(select(RAGDraft).where(RAGDraft.id == draft_id, RAGDraft.ticket_id == ticket_id))
        if record is None:
            raise KnowledgeNotFound("RAG draft was not found")
        return record

    def review_draft(self, ticket_id: str, draft_id: str, *, action: str, final_text: str | None, reason: str | None, agent_ref: str) -> RAGReview:
        draft = self.get_draft(ticket_id, draft_id)
        if action not in {"ACCEPT", "EDIT", "REJECT"}:
            raise ValueError("unsupported RAG review action")
        if action in {"ACCEPT", "EDIT"} and not (final_text or "").strip():
            raise ValueError("accept/edit requires a human-approved response")
        if action == "REJECT" and final_text is not None:
            raise ValueError("rejected draft cannot include final response text")
        if draft.status != "DRAFT":
            raise KnowledgeConflict("This draft already has a human decision")
        review = RAGReview(draft_id=draft.id, action=action, final_text=final_text, reason=reason, agent_ref=agent_ref)
        draft.status = action
        self.session.add(review)
        self.session.commit()
        self.session.refresh(review)
        return review
