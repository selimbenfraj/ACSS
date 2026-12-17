"""Lane-scoped knowledge document management API."""

from __future__ import annotations

from hashlib import sha256
import logging
import time
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request, Response
from sqlalchemy.exc import SQLAlchemyError

from ai_engine.rag.document_cleaner import normalize_text
from ai_engine.rag.document_loader import (
    DocumentParseError,
    DocumentTooLarge,
    ParserUnavailable,
    extract_document,
    max_document_bytes,
    safe_filename,
)
from ai_engine.classification.pii.anonymizer import PIIAnonymizer
from ai_engine.rag.chunker import chunking_settings
from backend.app.api.dependencies_tickets import get_ticket_repository, require_ticket_access
from backend.app.repositories.knowledge_repository import (
    KnowledgeConflict,
    KnowledgeNotFound,
    KnowledgeRepository,
)
from backend.app.schemas.rag import (
    DocumentListResponse,
    DocumentResponse,
    KnowledgeMetadataPatch,
    KnowledgePublication,
)
from backend.app.repositories.ticket_repository import TicketRepository
from backend.app.monitoring.rag_metrics import rag_metrics


router = APIRouter(dependencies=[Depends(require_ticket_access)])
logger = logging.getLogger(__name__)
Repo = Annotated[TicketRepository, Depends(get_ticket_repository)]
MAX_PAGE_SIZE = 100


def _knowledge_repo(repo: TicketRepository) -> KnowledgeRepository:
    return KnowledgeRepository(repo.session)


def _document_response(row) -> DocumentResponse:
    return DocumentResponse(
        row_id=row.row_id, document_id=row.document_id, version=row.version,
        title=row.title, source_type=row.source_type, filename=row.filename,
        lane=row.lane, visibility_scope=row.visibility_scope, language=row.language,
        content_fingerprint=row.content_fingerprint,
        ingestion_status=row.ingestion_status, index_status=row.index_status,
        dense_index_status=row.dense_index_status,
        publication_status=row.publication_status, active=row.active,
        chunk_count=row.chunk_count, embedding_model_id=row.embedding_model_id,
        indexing_config_version=row.indexing_config_version,
        created_at=row.created_at, updated_at=row.updated_at,
    )


def _not_found() -> HTTPException:
    return HTTPException(status_code=404, detail="Knowledge document was not found")


@router.post("/knowledge/documents", response_model=DocumentResponse, status_code=201)
async def upload_document(
    request: Request,
    repo: Repo,
    filename: Annotated[str, Header(alias="X-Document-Filename", max_length=255)],
    response: Response,
    title: str = Query(min_length=1, max_length=300),
    visibility_scope: str = Query(pattern="^(INTERNAL_IT|EXTERNAL_CUSTOMER|SHARED_APPROVED)$"),
    language: str | None = Query(default=None, max_length=16, pattern="^[a-z]{2}(-[A-Z]{2})?$"),
    document_id: str | None = Query(default=None, max_length=36),
    shared_approval_ref: str | None = Query(default=None, max_length=128),
) -> DocumentResponse:
    """Upload raw bytes; content is never included in logs or API responses."""
    try:
        filename = safe_filename(filename)
        body = bytearray()
        async for part in request.stream():
            body.extend(part)
            if len(body) > max_document_bytes():
                raise DocumentTooLarge("The document exceeds the configured size limit")
        body = bytes(body)
        sections = extract_document(filename, body)
        anonymizer = PIIAnonymizer()
        normalized = []
        for item in sections:
            clean = normalize_text(item.text)
            if clean:
                normalized.append({"text": anonymizer.anonymize_text(clean), "page": item.page, "section": item.section})
        text = "\n\n".join(item["text"] for item in normalized)
        if not text.strip():
            raise DocumentParseError("The document contains no extractable text")
        scope = visibility_scope
        lane = None if scope == "SHARED_APPROVED" else scope
        record, created = _knowledge_repo(repo).register_document(
            title=anonymizer.anonymize_text(title.strip()),
            filename=anonymizer.anonymize_text(filename),
            source_type=filename.rsplit(".", 1)[-1].casefold(), content=text,
            lane=lane, visibility_scope=scope, language=language,
            document_id=document_id, shared_approval_ref=shared_approval_ref,
            extracted_sections=normalized, content_fingerprint=sha256(body).hexdigest(),
        )
        response.status_code = 201 if created else 200
        return _document_response(record)
    except ParserUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from None
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Knowledge storage is unavailable") from None
    except DocumentTooLarge as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from None
    except (DocumentParseError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


@router.get("/knowledge/documents", response_model=DocumentListResponse)
def list_documents(
    repo: Repo,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=MAX_PAGE_SIZE),
) -> DocumentListResponse:
    rows, total = _knowledge_repo(repo).list_documents(page=page, page_size=page_size)
    return DocumentListResponse(items=[_document_response(row) for row in rows], page=page, page_size=page_size, total=total)


@router.patch("/knowledge/documents/{row_id}/metadata", response_model=DocumentResponse)
def update_metadata(row_id: str, payload: KnowledgeMetadataPatch, repo: Repo) -> DocumentResponse:
    try:
        row = _knowledge_repo(repo).update_draft_metadata(
            row_id,
            title=PIIAnonymizer().anonymize_text(payload.title.strip()) if payload.title else None,
            language=payload.language,
        )
        return _document_response(row)
    except KnowledgeNotFound:
        raise _not_found() from None
    except KnowledgeConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from None


@router.post("/knowledge/documents/{row_id}/ingest", response_model=DocumentResponse)
def ingest_document(row_id: str, request: Request, repo: Repo) -> DocumentResponse:
    knowledge = _knowledge_repo(repo)
    started = time.perf_counter()
    try:
        chunk_size, overlap = chunking_settings()
        knowledge.ingest_document(row_id, chunk_size=chunk_size, overlap=overlap)
        service = _rag_service(request)
        dense_status = service.ingest_dense(knowledge, row_id)
        row = knowledge.get_document(row_id)
        rag_metrics.record("ingestion_success", duration_ms=(time.perf_counter() - started) * 1000.0)
        if dense_status == "INDEXED":
            rag_metrics.record("indexed_chunks", amount=row.chunk_count)
        return _document_response(row)
    except KnowledgeNotFound:
        raise _not_found() from None
    except SQLAlchemyError:
        rag_metrics.record("ingestion_failure", duration_ms=(time.perf_counter() - started) * 1000.0)
        raise HTTPException(status_code=503, detail="Knowledge storage is unavailable") from None
    except Exception:
        rag_metrics.record("ingestion_failure", duration_ms=(time.perf_counter() - started) * 1000.0)
        logger.warning("knowledge ingestion failed", extra={"error_type": "INGESTION_ERROR"})
        raise HTTPException(status_code=422, detail="Knowledge document ingestion failed") from None


@router.post("/knowledge/documents/{row_id}/reindex", response_model=DocumentResponse)
def reindex_document(row_id: str, request: Request, repo: Repo) -> DocumentResponse:
    return ingest_document(row_id, request, repo)


@router.patch("/knowledge/documents/{row_id}/publication", response_model=DocumentResponse)
def set_publication(
    row_id: str,
    request: Request,
    status: KnowledgePublication,
    repo: Repo,
    shared_approval_ref: str | None = Query(default=None, max_length=128),
) -> DocumentResponse:
    knowledge = _knowledge_repo(repo)
    try:
        if status == KnowledgePublication.APPROVED:
            old_rows = knowledge.previously_active_versions(row_id)
            row = knowledge.publish_document(row_id, shared_approval_ref=shared_approval_ref)
            service = _rag_service(request)
            for old_row_id in old_rows:
                service.sync_publication(knowledge, old_row_id)
            service.sync_publication(knowledge, row_id)
            rag_metrics.record("published_documents")
        elif status == KnowledgePublication.RETIRED:
            row = knowledge.deactivate_document(row_id)
            _rag_service(request).sync_publication(knowledge, row_id)
        else:
            row = knowledge.get_document(row_id)
        return _document_response(row)
    except KnowledgeNotFound:
        raise _not_found() from None
    except (KnowledgeConflict, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from None
    except SQLAlchemyError:
        raise HTTPException(status_code=503, detail="Knowledge storage is unavailable") from None


def _rag_service(request: Request):
    from backend.app.services.rag_service import RagService
    service = getattr(request.app.state, "rag_service", None)
    if service is None:
        service = RagService()
        request.app.state.rag_service = service
    return service
