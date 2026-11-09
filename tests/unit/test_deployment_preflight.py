from scripts.deployment_preflight import validate


def _valid_env(monkeypatch):
    values = {
        "APP_DB_PASSWORD": "A" * 32,
        "MLFLOW_DB_PASSWORD": "B" * 32,
        "JWT_SECRET": "C" * 64,
        "BOOTSTRAP_ADMIN_EMAIL": "admin@acss.example",
        "BOOTSTRAP_ADMIN_PASSWORD": "D" * 18,
        "CORS_ORIGINS": "https://support.acss.example",
        "PUBLIC_APP_URL": "https://support.acss.example",
        "AUTH_REQUIRED": "true",
        "SMTP_HOST": "",
        "SMTP_USERNAME": "",
        "SMTP_PASSWORD": "",
        "SMTP_FROM_EMAIL": "",
        "SMTP_PORT": "587",
        "SMTP_STARTTLS": "true",
        "CHAT_WEBHOOK_URL": "",
        "LLM_ENABLED": "false",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)


def test_valid_production_environment_passes(monkeypatch):
    _valid_env(monkeypatch)
    errors, warnings = validate()
    assert errors == []
    assert any("SMTP is not configured" in warning for warning in warnings)


def test_placeholder_secrets_are_rejected(monkeypatch):
    _valid_env(monkeypatch)
    monkeypatch.setenv("JWT_SECRET", "REPLACE_WITH_RANDOM_SECRET_" + "x" * 40)
    errors, _ = validate()
    assert any("JWT_SECRET still contains a placeholder" in error for error in errors)


def test_insecure_public_urls_and_auth_disabled_are_rejected(monkeypatch):
    _valid_env(monkeypatch)
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    monkeypatch.setenv("PUBLIC_APP_URL", "http://support.acss.example")
    monkeypatch.setenv("CORS_ORIGINS", "http://support.acss.example")
    errors, _ = validate()
    assert any("AUTH_REQUIRED must be true" in error for error in errors)
    assert any("PUBLIC_APP_URL must be" in error for error in errors)
    assert any("CORS_ORIGINS entry" in error for error in errors)


def test_smtp_plaintext_and_webhook_http_are_rejected(monkeypatch):
    _valid_env(monkeypatch)
    monkeypatch.setenv("SMTP_HOST", "smtp.acss.example")
    monkeypatch.setenv("SMTP_FROM_EMAIL", "support@acss.example")
    monkeypatch.setenv("SMTP_STARTTLS", "false")
    monkeypatch.setenv("CHAT_WEBHOOK_URL", "http://chat.example/hook")
    errors, _ = validate()
    assert any("SMTP_STARTTLS must be true" in error for error in errors)
    assert any("CHAT_WEBHOOK_URL must be an absolute HTTPS URL" in error for error in errors)
