"""Add versioned knowledge documents, chunks, RAG drafts and reviews."""

from alembic import op
import sqlalchemy as sa


revision = "0002_knowledge_rag"
down_revision = "0001_ticket_schema"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "acss_knowledge_documents",
        sa.Column("row_id", sa.String(length=36), primary_key=True),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(length=300), nullable=False),
        sa.Column("source_type", sa.String(length=24), nullable=False),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("source_ref", sa.String(length=512)),
        sa.Column("lane", sa.String(length=32)),
        sa.Column("visibility_scope", sa.String(length=32), nullable=False),
        sa.Column("language", sa.String(length=16)),
        sa.Column("content_fingerprint", sa.String(length=64), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("extracted_sections", sa.JSON(), nullable=False),
        sa.Column("ingestion_status", sa.String(length=24), nullable=False),
        sa.Column("index_status", sa.String(length=24), nullable=False),
        sa.Column("dense_index_status", sa.String(length=24), nullable=False),
        sa.Column("publication_status", sa.String(length=24), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.Column("chunk_count", sa.Integer(), nullable=False),
        sa.Column("embedding_model_id", sa.String(length=256)),
        sa.Column("indexing_config_version", sa.String(length=64), nullable=False),
        sa.Column("shared_approval_ref", sa.String(length=128)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("document_id", "version", name="uq_acss_knowledge_document_version"),
    )
    op.create_index("ix_acss_knowledge_documents_scope", "acss_knowledge_documents", ["publication_status", "active", "visibility_scope", "lane"])
    op.create_index("ix_acss_knowledge_documents_fingerprint", "acss_knowledge_documents", ["content_fingerprint"])
    op.create_table(
        "acss_knowledge_chunks",
        sa.Column("chunk_id", sa.String(length=72), primary_key=True),
        sa.Column("document_row_id", sa.String(length=36), sa.ForeignKey("acss_knowledge_documents.row_id", ondelete="CASCADE"), nullable=False),
        sa.Column("document_id", sa.String(length=36), nullable=False),
        sa.Column("document_version", sa.Integer(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("page", sa.Integer()),
        sa.Column("section", sa.String(length=512)),
        sa.Column("lane", sa.String(length=32)),
        sa.Column("visibility_scope", sa.String(length=32), nullable=False),
        sa.Column("language", sa.String(length=16)),
        sa.Column("title", sa.String(length=300), nullable=False),
        sa.Column("publication_status", sa.String(length=24), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.Column("embedding_model_id", sa.String(length=256)),
        sa.Column("chunking_config_version", sa.String(length=64), nullable=False),
    )
    op.create_index("ix_acss_knowledge_chunks_doc", "acss_knowledge_chunks", ["document_row_id", "ordinal"])
    op.create_index("ix_acss_knowledge_chunks_scope", "acss_knowledge_chunks", ["lane", "visibility_scope", "publication_status", "active"])
    op.create_table(
        "acss_rag_drafts",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("ticket_id", sa.String(length=36), sa.ForeignKey("acss_tickets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("draft_text", sa.Text()),
        sa.Column("evidence_status", sa.String(length=32), nullable=False),
        sa.Column("citations", sa.JSON(), nullable=False),
        sa.Column("retrieved_chunk_ids", sa.JSON(), nullable=False),
        sa.Column("retrieved_evidence", sa.JSON(), nullable=False),
        sa.Column("provenance", sa.JSON(), nullable=False),
        sa.Column("requires_human_review", sa.Boolean(), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_acss_rag_drafts_ticket_created", "acss_rag_drafts", ["ticket_id", "created_at"])
    op.create_table(
        "acss_rag_reviews",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("draft_id", sa.String(length=36), sa.ForeignKey("acss_rag_drafts.id", ondelete="CASCADE"), nullable=False),
        sa.Column("action", sa.String(length=16), nullable=False),
        sa.Column("final_text", sa.Text()),
        sa.Column("reason", sa.String(length=1000)),
        sa.Column("agent_ref", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_acss_rag_reviews_draft_created", "acss_rag_reviews", ["draft_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_acss_rag_reviews_draft_created", table_name="acss_rag_reviews")
    op.drop_table("acss_rag_reviews")
    op.drop_index("ix_acss_rag_drafts_ticket_created", table_name="acss_rag_drafts")
    op.drop_table("acss_rag_drafts")
    op.drop_index("ix_acss_knowledge_chunks_scope", table_name="acss_knowledge_chunks")
    op.drop_index("ix_acss_knowledge_chunks_doc", table_name="acss_knowledge_chunks")
    op.drop_table("acss_knowledge_chunks")
    op.drop_index("ix_acss_knowledge_documents_fingerprint", table_name="acss_knowledge_documents")
    op.drop_index("ix_acss_knowledge_documents_scope", table_name="acss_knowledge_documents")
    op.drop_table("acss_knowledge_documents")
