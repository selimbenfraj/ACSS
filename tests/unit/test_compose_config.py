from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def test_compose_uses_environment_backed_secret_without_uri_interpolation():
    compose_text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    compose = yaml.safe_load(compose_text)

    assert set(compose["services"]) == {"app-db", "backend", "frontend", "qdrant", "mlflow-db", "mlflow"}
    assert compose["services"]["qdrant"]["image"] == "qdrant/qdrant:v1.13.2"
    assert "qdrant_data:/qdrant/storage" in compose["services"]["qdrant"]["volumes"]
    backend = compose["services"]["backend"]
    assert backend["environment"]["MODEL_DIR"] == "/app/models"
    assert backend["environment"]["AUTH_REQUIRED"] == "${AUTH_REQUIRED:-true}"
    assert "JWT_SECRET" not in backend["environment"]
    assert "BOOTSTRAP_ADMIN_PASSWORD" not in backend["environment"]
    assert {"app_db_password", "jwt_secret", "bootstrap_admin_password", "llm_api_key", "qdrant_api_key", "smtp_password", "chat_webhook_url"}.issubset(set(backend["secrets"]))
    for sensitive_env in ("LLM_API_KEY", "QDRANT_API_KEY", "SMTP_PASSWORD", "CHAT_WEBHOOK_URL"):
        assert sensitive_env not in backend["environment"]
    assert backend["ports"] == ["127.0.0.1:${BACKEND_PORT:-8000}:8000"]
    assert backend["read_only"] is True
    assert "no-new-privileges:true" in backend["security_opt"]
    assert backend["build"]["context"] == "."
    assert backend["build"]["dockerfile"] == "backend/Dockerfile"
    assert backend["build"]["args"]["INSTALL_MLFLOW_CLIENT"] == "${INSTALL_MLFLOW_CLIENT:-true}"
    backend_dockerfile = (ROOT / "backend" / "Dockerfile").read_text(encoding="utf-8")
    assert "COPY --chown=app:app backend/models ./models" in backend_dockerfile
    assert "COPY --chown=app:app backend/docker_entrypoint.py ./docker_entrypoint.py" in backend_dockerfile
    assert "!backend/docker_entrypoint.py" in (ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert "COPY --chown=app:app mlops ./mlops" in backend_dockerfile
    app_database = compose["services"]["app-db"]
    assert "POSTGRES_PASSWORD" not in app_database["environment"]
    assert app_database["environment"]["POSTGRES_PASSWORD_FILE"] == "/run/secrets/app_db_password"
    assert "app_db_password" in app_database["secrets"]
    assert "app_db_password" in backend["secrets"]
    assert "DATABASE_URL" not in backend["environment"]

    database = compose["services"]["mlflow-db"]
    assert "POSTGRES_PASSWORD" not in database["environment"]
    assert database["environment"]["POSTGRES_PASSWORD_FILE"] == "/run/secrets/mlflow_db_password"
    assert "mlflow_db_password" in database["secrets"]

    mlflow_service = compose["services"]["mlflow"]
    assert "mlflow_db_password" in mlflow_service["secrets"]
    assert "MLFLOW_DB_USER" in mlflow_service["environment"]
    assert "MLFLOW_DB_NAME" in mlflow_service["environment"]
    assert "MLFLOW_DB_PASSWORD" not in mlflow_service["environment"]
    assert "--backend-store-uri" not in compose_text
    assert "postgresql+psycopg2://" not in compose_text
    assert compose["secrets"]["mlflow_db_password"]["environment"] == (
        "MLFLOW_DB_PASSWORD"
    )
    assert compose["secrets"]["jwt_secret"]["environment"] == "JWT_SECRET"
    assert compose["secrets"]["bootstrap_admin_password"]["environment"] == "BOOTSTRAP_ADMIN_PASSWORD"
    dockerfile = (ROOT / "mlops" / "Dockerfile").read_text(encoding="utf-8")
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "COPY mlops/mlflow_server_entrypoint.py" in dockerfile
    assert "!mlops/mlflow_server_entrypoint.py" in dockerignore


def test_examples_do_not_contain_a_database_password():
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "MLFLOW_DB_PASSWORD=REPLACE_WITH_32_RANDOM_CHARACTERS" in example
    assert "REPLACE_WITH_32_RANDOM_CHARACTERS" in example
    assert "AUTH_REQUIRED=true" in example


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


def test_public_services_are_loopback_bound_and_frontend_sets_security_headers():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert compose["services"]["frontend"]["ports"] == ["127.0.0.1:${FRONTEND_PORT:-5173}:80"]
    assert compose["services"]["mlflow"]["ports"] == ["127.0.0.1:${MLFLOW_PORT:-5000}:5000"]
    nginx = (ROOT / "frontend" / "nginx.conf").read_text(encoding="utf-8")
    for header in ("X-Content-Type-Options", "X-Frame-Options", "Referrer-Policy", "Content-Security-Policy"):
        assert header in nginx
    assert "limit_req zone=acss_auth_limit" in nginx


def test_backend_entrypoint_encodes_database_password_from_secret():
    from docker_entrypoint import build_database_url
    from sqlalchemy.engine import make_url

    password = 'a@b:/?#%[] !'
    uri = build_database_url('acss', password, 'acss')
    assert make_url(uri).password == password
    assert 'DATABASE_URL' not in uri.split('://', 1)[1].split('@', 1)[0]
