from __future__ import annotations

from alembic import context
from sqlalchemy import engine_from_config, pool

from backend.app.database.session import TicketBase, ticket_database_url
from backend.app.models import ticket  # noqa: F401
from backend.app.models import knowledge_document  # noqa: F401
from backend.app.models import anomaly  # noqa: F401


config = context.config
target_metadata = TicketBase.metadata


def run_migrations_offline() -> None:
    context.configure(
        url=ticket_database_url(purpose="migration"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    supplied_connection = config.attributes.get("connection")
    if supplied_connection is not None:
        context.configure(
            connection=supplied_connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()
        return

    url = ticket_database_url(purpose="migration")
    connectable = engine_from_config(
        {"sqlalchemy.url": url},
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=True,
        )
        with context.begin_transaction():
            context.run_migrations()
    connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
