"""Ticket storage and development access dependencies."""

from __future__ import annotations

import os
from typing import Iterator

from fastapi import HTTPException, Request
from sqlalchemy import inspect
from sqlalchemy.orm import Session

from backend.app.database.session import TicketDatabase, ticket_database_url
from backend.app.models.ticket import TicketBase
from backend.app.repositories.ticket_repository import TicketRepository


def require_ticket_access(request: Request) -> None:
    """Allow unauthenticated ticket access only under explicit local-dev opt-in."""
    settings = getattr(request.app.state, "settings", None)
    environment = getattr(settings, "environment", None) or os.environ.get("ACSS_ENVIRONMENT", "development").casefold()
    enabled = os.environ.get("ACSS_TICKETS_DEV_ACCESS", "false").casefold() == "true"
    if environment != "development" or not enabled:
        raise HTTPException(status_code=503, detail="Ticket authentication is not configured")


def get_ticket_repository(request: Request) -> Iterator[TicketRepository]:
    database = getattr(request.app.state, "ticket_database", None)
    if not isinstance(database, TicketDatabase):
        try:
            database = TicketDatabase(ticket_database_url())
        except Exception:
            raise HTTPException(status_code=503, detail="Ticket storage is not configured") from None
        request.app.state.ticket_database = database
    expected = set(TicketBase.metadata.tables)
    try:
        existing = set(inspect(database.engine).get_table_names())
    except Exception:
        raise HTTPException(status_code=503, detail="Ticket storage is unavailable") from None
    if not expected.issubset(existing):
        raise HTTPException(status_code=503, detail="Ticket database schema is not initialized; run the explicit ticket database bootstrap")
    session: Session = database.session()
    try:
        yield TicketRepository(session)
    finally:
        session.close()
