"""Add explicit anomaly coverage and versioned service assignment metadata."""

from alembic import op
import sqlalchemy as sa


revision = "0005_anomaly_coverage_service"
down_revision = "0004_anomaly_incidents"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("acss_anomaly_windows", sa.Column("coverage_status", sa.String(24), nullable=False, server_default="MISSING_DATA"))
    op.add_column("acss_anomaly_windows", sa.Column("service_provenance", sa.String(24), nullable=False, server_default="UNKNOWN"))
    op.add_column("acss_incident_candidates", sa.Column("service_provenance", sa.String(24), nullable=False, server_default="UNKNOWN"))
    op.create_table(
        "acss_anomaly_monitor_scopes",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("lane", sa.String(32), nullable=False),
        sa.Column("service_key", sa.String(96), nullable=False),
        sa.Column("service_provenance", sa.String(24), nullable=False, server_default="HUMAN_CONFIRMED"),
        sa.Column("active_from", sa.DateTime(timezone=True), nullable=False),
        sa.Column("stopped_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("lane", "service_key", name="uq_acss_anomaly_scope"),
    )
    op.create_table(
        "acss_anomaly_collection_coverage",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("lane", sa.String(32), nullable=False),
        sa.Column("service_key", sa.String(96), nullable=False),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("window_minutes", sa.Integer(), nullable=False),
        sa.Column("coverage_complete", sa.Boolean(), nullable=False),
        sa.Column("declared_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("lane", "service_key", "window_start", "window_minutes", name="uq_acss_anomaly_coverage"),
    )
    op.create_index("ix_acss_anomaly_coverage_window", "acss_anomaly_collection_coverage", ["lane", "service_key", "window_start"])
    op.create_table(
        "acss_anomaly_worker_heartbeat",
        sa.Column("worker_id", sa.String(64), primary_key=True),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_successful_cycle_at", sa.DateTime(timezone=True)),
        sa.Column("processing_lag_seconds", sa.Float()),
        sa.Column("cycle_duration_ms", sa.Float()),
        sa.Column("processed_events", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("consecutive_failures", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("isolation_forest_state", sa.String(24), nullable=False, server_default="UNAVAILABLE"),
        sa.Column("diagnostic_code", sa.String(48)),
    )
    op.create_table(
        "acss_incident_ticket_suggestions",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("incident_id", sa.String(36), sa.ForeignKey("acss_incident_candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("ticket_id", sa.String(36), sa.ForeignKey("acss_tickets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("lane", sa.String(32), nullable=False),
        sa.Column("service_key", sa.String(96), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="SUGGESTED"),
        sa.Column("reason_code", sa.String(48), nullable=False, server_default="SAME_ANOMALOUS_WINDOW"),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reviewed_at", sa.DateTime(timezone=True)),
        sa.Column("reviewed_by", sa.String(128)),
        sa.UniqueConstraint("incident_id", "ticket_id", name="uq_acss_incident_ticket_suggestion"),
    )
    with op.batch_alter_table("acss_tickets") as batch:
        batch.add_column(sa.Column("service_id", sa.String(96), nullable=True))
        batch.add_column(sa.Column("service_provenance", sa.String(24), nullable=False, server_default="UNKNOWN"))
        batch.add_column(sa.Column("ai_service_suggestion", sa.String(96), nullable=True))


def downgrade() -> None:
    op.drop_table("acss_incident_ticket_suggestions")
    with op.batch_alter_table("acss_tickets") as batch:
        batch.drop_column("ai_service_suggestion")
        batch.drop_column("service_provenance")
        batch.drop_column("service_id")
    op.drop_index("ix_acss_anomaly_coverage_window", table_name="acss_anomaly_collection_coverage")
    op.drop_table("acss_anomaly_collection_coverage")
    op.drop_table("acss_anomaly_worker_heartbeat")
    op.drop_table("acss_anomaly_monitor_scopes")
    op.drop_column("acss_incident_candidates", "service_provenance")
    op.drop_column("acss_anomaly_windows", "service_provenance")
    op.drop_column("acss_anomaly_windows", "coverage_status")
