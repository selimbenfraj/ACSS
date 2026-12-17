"""Regression coverage for the monitoring API-key security contract."""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from backend.app.api.dependencies import require_monitoring_auth
from backend.app.config import ACSSSettings, ConfigurationError


SYNTHETIC_KEY = "synthetic-monitoring-key-with-enough-entropy-123"
PROTECTED_ENVIRONMENTS = ("staging", "production")


def _settings(environment: str, api_key: str | None = None) -> ACSSSettings:
    values = {
        "ACSS_ENVIRONMENT": environment,
        "ACSS_CLASSIFIER_MODE": "development" if environment == "development" else "mlflow",
        "ACSS_MONITORING_API_KEY": api_key or "",
    }
    if environment in PROTECTED_ENVIRONMENTS:
        values.update({"ACSS_MODEL_NAME": "synthetic-model", "ACSS_MODEL_ALIAS": "champion"})
    return ACSSSettings.from_environment(values)


def _request(settings: ACSSSettings) -> SimpleNamespace:
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(settings=settings)))


def test_development_documented_monitoring_configuration_needs_no_key() -> None:
    settings = _settings("development").validate()

    assert settings.environment == "development"
    assert settings.monitoring_api_key is None
    assert require_monitoring_auth(None, _request(settings)) is None


@pytest.mark.parametrize("environment", PROTECTED_ENVIRONMENTS)
def test_staging_and_production_require_a_monitoring_key(environment: str) -> None:
    with pytest.raises(ConfigurationError, match="monitoring requires"):
        _settings(environment).validate()
    assert _settings(environment, SYNTHETIC_KEY).validate().environment == environment


@pytest.mark.parametrize("environment", PROTECTED_ENVIRONMENTS)
def test_missing_key_is_rejected_where_required(environment: str) -> None:
    with pytest.raises(HTTPException) as error:
        require_monitoring_auth(None, _request(_settings(environment)))

    assert error.value.status_code == 503


@pytest.mark.parametrize("environment", PROTECTED_ENVIRONMENTS)
def test_invalid_key_is_rejected(environment: str) -> None:
    settings = _settings(environment, SYNTHETIC_KEY)

    with pytest.raises(HTTPException) as error:
        require_monitoring_auth("invalid-synthetic-key", _request(settings))

    assert error.value.status_code == 401
    assert error.value.headers["WWW-Authenticate"] == "ApiKey"


@pytest.mark.parametrize("environment", PROTECTED_ENVIRONMENTS)
def test_valid_key_is_accepted(environment: str) -> None:
    assert (
        require_monitoring_auth(SYNTHETIC_KEY, _request(_settings(environment, SYNTHETIC_KEY)))
        is None
    )


def test_short_key_is_rejected_and_never_exposed() -> None:
    settings = _settings("production", "too-short")

    with pytest.raises(ConfigurationError, match="monitoring requires"):
        settings.validate()

    protected = _settings("production", SYNTHETIC_KEY)
    assert SYNTHETIC_KEY not in repr(protected)
    with pytest.raises(HTTPException) as error:
        require_monitoring_auth("invalid-synthetic-key", _request(protected))
    assert SYNTHETIC_KEY not in str(error.value.detail)
