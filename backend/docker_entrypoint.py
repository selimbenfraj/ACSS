"""Load mounted runtime secrets and start the ACSS API."""
from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy.engine import URL


def build_database_url(
    username: str,
    password: str,
    database: str,
    *,
    host: str = "app-db",
) -> str:
    return URL.create(
        drivername="postgresql+psycopg",
        username=username,
        password=password,
        host=host,
        port=5432,
        database=database,
    ).render_as_string(hide_password=False)


def main() -> None:
    secret_files = {
        "APP_DB_PASSWORD": "/run/secrets/app_db_password",
        "JWT_SECRET": "/run/secrets/jwt_secret",
        "BOOTSTRAP_ADMIN_PASSWORD": "/run/secrets/bootstrap_admin_password",
        "LLM_API_KEY": "/run/secrets/llm_api_key",
        "QDRANT_API_KEY": "/run/secrets/qdrant_api_key",
        "SMTP_PASSWORD": "/run/secrets/smtp_password",
        "CHAT_WEBHOOK_URL": "/run/secrets/chat_webhook_url",
    }

    for variable, path in secret_files.items():
        secret_path = Path(path)

        if not secret_path.is_file():
            raise RuntimeError(f"Required secret file is missing: {path}")

        secret_value = secret_path.read_text(
            encoding="utf-8"
        ).rstrip("\r\n")

        os.environ[variable] = secret_value

    os.environ["DATABASE_URL"] = build_database_url(
        username=os.environ["APP_DB_USER"],
        password=os.environ["APP_DB_PASSWORD"],
        database=os.environ["APP_DB_NAME"],
    )

    os.execvp(
        "uvicorn",
        [
            "uvicorn",
            "app.main:app",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ],
    )


if __name__ == "__main__":
    main()
