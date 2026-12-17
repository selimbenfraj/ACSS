"""Explicit, non-destructive bootstrap for a fresh ACSS ticket database."""

from __future__ import annotations

import argparse
from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy import inspect  # noqa: E402

from backend.app.database.session import TicketBase, TicketDatabase, ticket_database_url  # noqa: E402
from backend.app.models.ticket import AgentDecision, Ticket, TicketEventRecord, TicketTriage  # noqa: F401,E402
from backend.app.models.knowledge_document import KnowledgeChunk, KnowledgeDocument, RAGDraft, RAGReview  # noqa: F401,E402
from backend.app.models.anomaly import AnomalyProcessedEvent, AnomalyWindowRecord, IncidentCandidate, IncidentTicketLink, IncidentAlert  # noqa: F401,E402


def _alembic_config(connection) -> Config:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "backend" / "app" / "database" / "migrations"))
    config.attributes["connection"] = connection
    return config


def _migration_head() -> str | None:
    config = Config(str(ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT / "backend" / "app" / "database" / "migrations"))
    return ScriptDirectory.from_config(config).get_current_head()


def bootstrap_schema(engine, *, apply: bool) -> str:
    existing = set(inspect(engine).get_table_names())
    expected = set(TicketBase.metadata.tables)
    if not apply:
        if not expected.issubset(existing):
            raise RuntimeError("ticket schema is missing")
        with engine.connect() as connection:
            current = MigrationContext.configure(connection).get_current_revision()
        if current != _migration_head():
            raise RuntimeError("ticket schema is not at the current Alembic revision")
        return "present"
    if existing and "alembic_version" not in existing:
        raise RuntimeError("refusing existing unversioned schema; verify it before adoption")
    if existing - expected - {"alembic_version"}:
        raise RuntimeError("refusing partial or non-dedicated ticket database")
    if "alembic_version" in existing and not expected.issubset(existing):
        raise RuntimeError("refusing partial or non-dedicated ticket database")
    with engine.begin() as connection:
        previous = MigrationContext.configure(connection).get_current_revision()
        command.upgrade(_alembic_config(connection), "head")
        current = MigrationContext.configure(connection).get_current_revision()
    if current != _migration_head():
        raise RuntimeError("ticket migration did not reach the expected revision")
    return "created" if previous is None else "already_present"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check", action="store_true", help="verify that the schema already exists")
    action.add_argument("--apply", action="store_true", help="apply versioned migrations to an empty or verified migrated application database")
    args = parser.parse_args()
    database = TicketDatabase(
        ticket_database_url(purpose="migration" if args.apply else "runtime")
    )
    try:
        try:
            result = bootstrap_schema(database.engine, apply=args.apply)
        except RuntimeError as exc:
            print(f"ticket_schema={str(exc).replace(' ', '_')}")
            return 2
        print(f"ticket_schema={result}")
        return 0
    finally:
        database.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
