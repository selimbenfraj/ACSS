"""Start MLflow with a PostgreSQL URI built from its mounted secret file."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from sqlalchemy.engine import URL


PASSWORD_FILE = Path("/run/secrets/mlflow_db_password")


def build_backend_store_uri(
    username: str, password: str, database: str, *, host: str = "mlflow-db"
) -> str:
    """Build an SQLAlchemy URI with credentials safely percent-encoded."""
    if not username or not password or not database or not host:
        raise ValueError("Database username, password, database, and host are required")
    return URL.create(
        drivername="postgresql+psycopg2",
        username=username,
        password=password,
        host=host,
        port=5432,
        database=database,
    ).render_as_string(hide_password=False)


def main() -> None:
    password = PASSWORD_FILE.read_text(encoding="utf-8").rstrip("\r\n")
    backend_uri = build_backend_store_uri(
        username=os.environ["MLFLOW_DB_USER"],
        password=password,
        database=os.environ["MLFLOW_DB_NAME"],
    )

    # Invoke the Click command in-process: keep the credential URI out of Compose
    # configuration and the operating system process argument list.
    from mlflow.cli import server

    server.main(
        args=["--backend-store-uri", backend_uri, *sys.argv[1:]],
        prog_name="mlflow server",
        standalone_mode=False,
    )


if __name__ == "__main__":
    main()
