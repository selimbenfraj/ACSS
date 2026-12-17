"""Explicit ticket database setup, isolated from MLflow's metadata store."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

from sqlalchemy import Engine, create_engine, inspect
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class TicketBase(DeclarativeBase):
    """Declarative base for application-owned ticket data only."""


def ticket_database_url(
    environ: dict[str, str] | None = None, *, purpose: str = "runtime"
) -> str:
    if purpose not in {"runtime", "migration"}:
        raise ValueError("ticket database purpose must be runtime or migration")
    values = os.environ if environ is None else environ
    variable = (
        "ACSS_TICKETS_MIGRATION_DATABASE_URL_FILE"
        if purpose == "migration"
        else "ACSS_TICKETS_DATABASE_URL_FILE"
    )
    secret_file = values.get(variable, "").strip()
    configured = values.get(
        "ACSS_TICKETS_MIGRATION_DATABASE_URL"
        if purpose == "migration"
        else "ACSS_TICKETS_DATABASE_URL",
        "",
    ).strip()
    environment = values.get("ACSS_ENVIRONMENT", "development").strip().casefold()
    if secret_file:
        try:
            configured = Path(secret_file).read_text(encoding="utf-8").strip()
        except OSError:
            raise RuntimeError("ticket database URL secret file is unavailable") from None
        if not configured:
            raise RuntimeError("ticket database URL secret file is empty")
    if environment in {"production", "staging"} and not secret_file:
        raise RuntimeError(f"{variable} is required outside development")
    if configured:
        if environment in {"production", "staging"} and purpose == "runtime" and not configured.startswith(("postgresql://", "postgresql+psycopg2://")):
            raise RuntimeError("staging/production ticket storage requires PostgreSQL")
        if environment in {"production", "staging"}:
            try:
                parsed = make_url(configured)
            except Exception:
                raise RuntimeError("ticket database URL is invalid") from None
            if (
                parsed.get_backend_name() != "postgresql"
                or not parsed.host
                or not parsed.database
                or parsed.database.casefold() in {"mlflow", "mlflow_db"}
                or not parsed.username
            ):
                raise RuntimeError("ticket database URL must target a dedicated PostgreSQL database")
        return configured
    if environment in {"production", "staging"}:
        raise RuntimeError("ACSS_TICKETS_DATABASE_URL is required outside development")
    path = Path(values.get("ACSS_TICKETS_SQLITE_PATH", ".tickets/acss-tickets.sqlite3"))
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path.as_posix()}"


class TicketDatabase:
    """Create sessions for the explicitly configured application database."""

    def __init__(self, url: str) -> None:
        kwargs = {"check_same_thread": False} if url.startswith("sqlite:") else {}
        self.engine: Engine = create_engine(url, pool_pre_ping=True, connect_args=kwargs)
        self._sessions = sessionmaker(self.engine, expire_on_commit=False)

    def session(self) -> Session:
        return self._sessions()

    def dispose(self) -> None:
        self.engine.dispose()

    def schema_state(self) -> tuple[str, ...]:
        return tuple(sorted(inspect(self.engine).get_table_names()))


def get_ticket_session(database: TicketDatabase) -> Iterator[Session]:
    session = database.session()
    try:
        yield session
    finally:
        session.close()
