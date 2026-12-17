from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def test_compose_uses_file_backed_secret_without_uri_interpolation():
    compose_text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    compose = yaml.safe_load(compose_text)

    assert {"mlflow-db", "mlflow", "backend"} <= set(compose["services"])
    database = compose["services"]["mlflow-db"]
    assert "POSTGRES_PASSWORD" not in database["environment"]
    assert database["environment"]["POSTGRES_PASSWORD_FILE"] == (
        "/run/secrets/mlflow_db_password"
    )
    assert "mlflow_db_password" in database["secrets"]

    mlflow_service = compose["services"]["mlflow"]
    assert "mlflow_db_password" in mlflow_service["secrets"]
    assert "MLFLOW_DB_USER" in mlflow_service["environment"]
    assert "MLFLOW_DB_NAME" in mlflow_service["environment"]
    assert "MLFLOW_DB_PASSWORD" not in mlflow_service["environment"]
    assert "--backend-store-uri" not in compose_text
    assert "postgresql+psycopg2://" not in compose_text

    # The password is supplied by an external file-backed Compose secret. The
    # file itself is never read, copied, or interpolated into a database URI.
    secret = compose["secrets"]["mlflow_db_password"]
    assert secret == {"file": "../acss-local-secrets/mlflow_db_password"}
    assert "environment" not in secret

    dockerfile = (ROOT / "mlops" / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "COPY mlops/mlflow_server_entrypoint.py" in dockerfile
    assert "!mlops/mlflow_server_entrypoint.py" in dockerignore


def test_examples_do_not_contain_a_database_password():
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "MLFLOW_DB_PASSWORD=" not in example
    assert "change-me-local-only" not in example


def test_env_file_is_ignored_and_not_tracked():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ".env" in gitignore


def test_database_uri_encodes_special_password_characters():
    from mlops.mlflow_server_entrypoint import build_backend_store_uri
    from sqlalchemy.engine import make_url

    password = 'p@ss:/?#%[] !'
    uri = build_backend_store_uri("mlflow", password, "mlflow")

    assert make_url(uri).password == password
    assert "@" not in uri.split("://", 1)[1].split("@", 1)[0]


def test_backend_image_includes_rag_modules_required_at_import_time():
    dockerfile = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "COPY ai_engine/rag ./ai_engine/rag" in dockerfile
    assert "!ai_engine/rag/" in dockerignore
    assert "!ai_engine/rag/**" in dockerignore
    assert "COPY alembic.ini ./alembic.ini" in dockerfile
    assert "!alembic.ini" in dockerignore
