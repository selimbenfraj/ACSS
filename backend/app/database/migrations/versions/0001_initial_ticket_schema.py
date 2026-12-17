"""Create the application-owned dual-lane ticket schema."""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa


revision = "0001_ticket_schema"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "acss_tickets",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("lane", sa.String(length=32), nullable=False),
        sa.Column("language_code", sa.String(length=16)),
        sa.Column("requester_ref", sa.String(length=128)),
        sa.Column("subject", sa.String(length=300), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("approved_category", sa.String(length=64)),
        sa.Column("approved_priority", sa.String(length=16)),
        sa.Column("assigned_team", sa.String(length=96)),
        sa.Column("assigned_agent_ref", sa.String(length=128)),
        sa.Column("approved_sentiment", sa.String(length=16)),
        sa.Column("resolution", sa.Text()),
        sa.Column("affected_users", sa.Integer()),
        sa.Column("idempotency_key", sa.String(length=128)),
        sa.Column("request_digest", sa.String(length=64)),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("idempotency_key", name="uq_acss_tickets_idempotency"),
    )
    op.create_index("ix_acss_tickets_lane_status", "acss_tickets", ["lane", "status"])
    op.create_index("ix_acss_tickets_priority", "acss_tickets", ["approved_priority"])
    op.create_index("ix_acss_tickets_team", "acss_tickets", ["assigned_team"])

    op.create_table(
        "acss_ticket_triages",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("ticket_id", sa.String(length=36), sa.ForeignKey("acss_tickets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("duration_ms", sa.Float(), nullable=False),
        sa.Column("requires_manual_review", sa.Boolean(), nullable=False),
        sa.Column("recommendation", sa.JSON(), nullable=False),
    )
    op.create_index("ix_acss_ticket_triages_ticket_created", "acss_ticket_triages", ["ticket_id", "created_at"])

    op.create_table(
        "acss_agent_decisions",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("ticket_id", sa.String(length=36), sa.ForeignKey("acss_tickets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("triage_id", sa.String(length=36), sa.ForeignKey("acss_ticket_triages.id")),
        sa.Column("attribute", sa.String(length=32), nullable=False),
        sa.Column("action", sa.String(length=16), nullable=False),
        sa.Column("original_recommendation", sa.String(length=300)),
        sa.Column("final_value", sa.String(length=300)),
        sa.Column("override_reason", sa.String(length=1000)),
        sa.Column("agent_ref", sa.String(length=128), nullable=False),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_acss_agent_decisions_ticket_time", "acss_agent_decisions", ["ticket_id", "decided_at"])

    op.create_table(
        "acss_ticket_events",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("ticket_id", sa.String(length=36), sa.ForeignKey("acss_tickets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("event_type", sa.String(length=48), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
    )
    op.create_index("ix_acss_ticket_events_type_time", "acss_ticket_events", ["event_type", "occurred_at"])


def downgrade() -> None:
    op.drop_index("ix_acss_ticket_events_type_time", table_name="acss_ticket_events")
    op.drop_table("acss_ticket_events")
    op.drop_index("ix_acss_agent_decisions_ticket_time", table_name="acss_agent_decisions")
    op.drop_table("acss_agent_decisions")
    op.drop_index("ix_acss_ticket_triages_ticket_created", table_name="acss_ticket_triages")
    op.drop_table("acss_ticket_triages")
    op.drop_index("ix_acss_tickets_team", table_name="acss_tickets")
    op.drop_index("ix_acss_tickets_priority", table_name="acss_tickets")
    op.drop_index("ix_acss_tickets_lane_status", table_name="acss_tickets")
    op.drop_table("acss_tickets")
