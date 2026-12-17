"""Add isolated anomaly event, incident, relation and alert tables."""

from alembic import op
import sqlalchemy as sa


revision = "0004_anomaly_incidents"
down_revision = "0003_rag_draft_details"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "acss_anomaly_processed_events",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("processed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("outcome", sa.String(32), nullable=False),
    )
    op.create_table(
        "acss_anomaly_windows",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("lane", sa.String(32), nullable=False),
        sa.Column("service_key", sa.String(96), nullable=False),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("window_minutes", sa.Integer(), nullable=False),
        sa.Column("ticket_count", sa.Integer(), nullable=False),
        sa.Column("update_activity_count", sa.Integer(), nullable=False),
        sa.Column("features_json", sa.JSON(), nullable=False),
        sa.Column("detector_result_json", sa.JSON(), nullable=False),
        sa.Column("baseline_json", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("lane", "service_key", "window_start", "window_minutes", name="uq_acss_anomaly_window"),
    )
    op.create_index("ix_acss_anomaly_windows_scope_time", "acss_anomaly_windows", ["lane", "service_key", "window_start"])
    op.create_table(
        "acss_incident_candidates",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("dedupe_key", sa.String(64), nullable=False),
        sa.Column("lane", sa.String(32), nullable=False),
        sa.Column("service_key", sa.String(96), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        sa.Column("first_observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_observed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("related_ticket_count", sa.Integer(), nullable=False),
        sa.Column("ai_recommendation_json", sa.JSON(), nullable=False),
        sa.Column("human_decision_json", sa.JSON()),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("dedupe_key", name="uq_acss_incident_dedupe_key"),
    )
    op.create_index("ix_acss_incident_candidates_lane_status", "acss_incident_candidates", ["lane", "status"])
    op.create_table(
        "acss_incident_ticket_links",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("incident_id", sa.String(36), sa.ForeignKey("acss_incident_candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("ticket_id", sa.String(36), sa.ForeignKey("acss_tickets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("linked_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("incident_id", "ticket_id", name="uq_acss_incident_ticket"),
    )
    op.create_table(
        "acss_incident_alerts",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("incident_id", sa.String(36), sa.ForeignKey("acss_incident_candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("lane", sa.String(32), nullable=False),
        sa.Column("severity", sa.String(16), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("explanation", sa.String(500), nullable=False),
        sa.Column("evidence_json", sa.JSON(), nullable=False),
        sa.Column("acknowledged_by", sa.String(128)),
        sa.Column("acknowledged_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_acss_incident_alerts_status_created", "acss_incident_alerts", ["status", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_acss_incident_alerts_status_created", table_name="acss_incident_alerts")
    op.drop_table("acss_incident_alerts")
    op.drop_table("acss_incident_ticket_links")
    op.drop_index("ix_acss_incident_candidates_lane_status", table_name="acss_incident_candidates")
    op.drop_table("acss_incident_candidates")
    op.drop_index("ix_acss_anomaly_windows_scope_time", table_name="acss_anomaly_windows")
    op.drop_table("acss_anomaly_windows")
    op.drop_table("acss_anomaly_processed_events")
