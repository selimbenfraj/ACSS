import pytest

from backend.app.config import ACSSSettings, ConfigurationError


def test_development_configuration_needs_no_real_model_or_secret(tmp_path):
    settings = ACSSSettings.from_environment(
        {
            "ACSS_ENVIRONMENT": "development",
            "ACSS_CLASSIFIER_MODE": "development",
            "ACSS_MONITORING_DB": str(tmp_path / "monitoring.sqlite3"),
        }
    ).validate()

    assert settings.environment == "development"
    assert settings.classifier_mode == "development"
    assert settings.model_name is None
    assert settings.monitoring_db == tmp_path / "monitoring.sqlite3"


def test_development_candidate_requires_an_explicit_artifact_and_digest(tmp_path):
    settings = ACSSSettings.from_environment(
        {
            "ACSS_ENVIRONMENT": "development",
            "ACSS_CLASSIFIER_MODE": "development_candidate",
            "ACSS_CANDIDATE_MODEL_PATH": str(tmp_path / "selected_pipeline.skops"),
            "ACSS_CANDIDATE_MODEL_SHA256": "a" * 64,
        }
    ).validate()
    assert settings.classifier_mode == "development_candidate"
    assert settings.candidate_model_sha256 == "a" * 64


@pytest.mark.parametrize(
    "values",
    [
        {"ACSS_ENVIRONMENT": "development", "ACSS_CLASSIFIER_MODE": "development_candidate"},
        {
            "ACSS_ENVIRONMENT": "development",
            "ACSS_CLASSIFIER_MODE": "development_candidate",
            "ACSS_CANDIDATE_MODEL_PATH": "candidate.skops",
            "ACSS_CANDIDATE_MODEL_SHA256": "not-a-digest",
        },
        {
            "ACSS_ENVIRONMENT": "production",
            "ACSS_CLASSIFIER_MODE": "development_candidate",
            "ACSS_CANDIDATE_MODEL_PATH": "candidate.skops",
            "ACSS_CANDIDATE_MODEL_SHA256": "a" * 64,
        },
    ],
)
def test_candidate_mode_is_explicit_and_never_allowed_outside_development(values):
    with pytest.raises(ConfigurationError):
        ACSSSettings.from_environment(values).validate()


@pytest.mark.parametrize(
    "values",
    [
        {"ACSS_CLASSIFIER_MODE": "unknown"},
        {
            "ACSS_ENVIRONMENT": "production",
            "ACSS_CLASSIFIER_MODE": "development",
        },
        {
            "ACSS_CLASSIFIER_MODE": "mlflow",
            "ACSS_MODEL_NAME": "classifier",
        },
        {
            "ACSS_CLASSIFIER_MODE": "mlflow",
            "ACSS_MODEL_NAME": "classifier",
            "ACSS_MODEL_VERSION": "3",
            "ACSS_MODEL_ALIAS": "champion",
        },
        {
            "ACSS_CLASSIFIER_MODE": "mlflow",
            "ACSS_MODEL_NAME": "classifier",
            "ACSS_MODEL_ALIAS": "candidate",
        },
    ],
)
def test_invalid_mode_or_model_selection_fails_closed(values):
    with pytest.raises(ConfigurationError):
        ACSSSettings.from_environment(values).validate()


def test_production_requires_monitoring_key_without_disclosing_it():
    secret = "synthetic-monitoring-key-which-is-not-for-logs"
    settings = ACSSSettings.from_environment(
        {
            "ACSS_ENVIRONMENT": "production",
            "ACSS_CLASSIFIER_MODE": "mlflow",
            "ACSS_MODEL_NAME": "classifier",
            "ACSS_MODEL_ALIAS": "champion",
            "ACSS_MONITORING_API_KEY": secret,
        }
    )

    assert secret not in repr(settings)
    assert settings.validate() is settings
    assert secret not in repr(settings)
    settings_without_key = ACSSSettings.from_environment(
        {
            "ACSS_ENVIRONMENT": "production",
            "ACSS_CLASSIFIER_MODE": "mlflow",
            "ACSS_MODEL_NAME": "classifier",
            "ACSS_MODEL_ALIAS": "champion",
        }
    )
    with pytest.raises(ConfigurationError, match="monitoring requires"):
        settings_without_key.validate()


def test_invalid_monitoring_bounds_fail_with_actionable_names_only():
    with pytest.raises(ConfigurationError, match="ACSS_MONITORING_BUSY_TIMEOUT_MS"):
        ACSSSettings.from_environment(
            {"ACSS_MONITORING_BUSY_TIMEOUT_MS": "0"}
        ).validate()
    with pytest.raises(ConfigurationError, match="ACSS_MONITORING_SHUTDOWN_TIMEOUT_SECONDS"):
        ACSSSettings.from_environment(
            {"ACSS_MONITORING_SHUTDOWN_TIMEOUT_SECONDS": "61"}
        ).validate()


def test_cors_requires_explicit_http_origin_and_rejects_wildcard():
    settings = ACSSSettings.from_environment(
        {"ACSS_CORS_ALLOWED_ORIGINS": "https://frontend.example.test, http://localhost:3000"}
    ).validate()
    assert settings.cors_allowed_origins == (
        "https://frontend.example.test",
        "http://localhost:3000",
    )
    with pytest.raises(ConfigurationError, match="explicit HTTP"):
        ACSSSettings.from_environment(
            {"ACSS_CORS_ALLOWED_ORIGINS": "*"}
        ).validate()
