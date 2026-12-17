"""Persist RAG escalation and next-step fields."""

from alembic import op
import sqlalchemy as sa


revision = "0003_rag_draft_details"
down_revision = "0002_knowledge_rag"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("acss_rag_drafts", sa.Column("escalation_reason", sa.String(length=1000), nullable=True))
    op.add_column("acss_rag_drafts", sa.Column("suggested_next_steps", sa.JSON(), nullable=False, server_default="[]"))


def downgrade() -> None:
    op.drop_column("acss_rag_drafts", "suggested_next_steps")
    op.drop_column("acss_rag_drafts", "escalation_reason")
