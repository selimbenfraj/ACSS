"""Validated runtime configuration for the ACSS API process."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import os
from pathlib import Path
from typing import Mapping
from urllib.parse import urlsplit


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


class ConfigurationError(ValueError):
    """A runtime setting is missing or outside its supported contract."""


def _optional(environ: Mapping[str, str], name: str) -> str | None:
    value = environ.get(name, "").strip()
    return value or None


def _integer(environ: Mapping[str, str], name: str, default: int) -> int:
    value = _optional(environ, name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        raise ConfigurationError(f"{name} must be an integer") from None


def _float(environ: Mapping[str, str], name: str, default: float) -> float:
    value = _optional(environ, name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        raise ConfigurationError(f"{name} must be numeric") from None


@dataclass(frozen=True)
class ACSSSettings:
    """One parsed application configuration; secret values are never repr'd."""

    environment: str
    classifier_mode: str | None
    model_name: str | None
    model_version: str | None
    model_alias: str | None
    candidate_model_path: Path | None = None
    candidate_model_sha256: str | None = None
    monitoring_api_key: str | None = field(default=None, repr=False, compare=False)
    monitoring_db: Path = REPOSITORY_ROOT / ".monitoring" / "acss-monitoring.sqlite3"
    monitoring_busy_timeout_ms: int = 5_000
    monitoring_retention_days: int = 0
    monitoring_retention_batch_size: int = 1_000
    monitoring_shutdown_timeout_seconds: float = 10.0
    cors_allowed_origins: tuple[str, ...] = ()

    @staticmethod
    def cors_origins_from_environment(
        environ: Mapping[str, str] | None = None,
    ) -> tuple[str, ...]:
        """Read only the import-time CORS option needed to build middleware."""
        values = os.environ if environ is None else environ
        return tuple(
            origin.strip().rstrip("/")
            for origin in (_optional(values, "ACSS_CORS_ALLOWED_ORIGINS") or "").split(",")
            if origin.strip()
        )

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str] | None = None
    ) -> ACSSSettings:
        """Parse supported variables without logging or exposing their values."""
        values = os.environ if environ is None else environ
        mode = _optional(values, "ACSS_CLASSIFIER_MODE")
        mode = mode.casefold() if mode else None
        environment = _optional(values, "ACSS_ENVIRONMENT")
        if environment is None:
            environment = "production" if mode == "mlflow" else "development"
        configured_db = _optional(values, "ACSS_MONITORING_DB")
        timeout = _float(values, "ACSS_MONITORING_SHUTDOWN_TIMEOUT_SECONDS", 10.0)
        return cls(
            environment=environment.casefold(),
            classifier_mode=mode,
            model_name=_optional(values, "ACSS_MODEL_NAME"),
            model_version=_optional(values, "ACSS_MODEL_VERSION"),
            model_alias=_optional(values, "ACSS_MODEL_ALIAS"),
            candidate_model_path=(
                Path(value).expanduser()
                if (value := _optional(values, "ACSS_CANDIDATE_MODEL_PATH"))
                else None
            ),
            candidate_model_sha256=_optional(values, "ACSS_CANDIDATE_MODEL_SHA256"),
            monitoring_api_key=_optional(values, "ACSS_MONITORING_API_KEY"),
            monitoring_db=(
                Path(configured_db).expanduser()
                if configured_db
                else REPOSITORY_ROOT / ".monitoring" / "acss-monitoring.sqlite3"
            ),
            monitoring_busy_timeout_ms=_integer(
                values, "ACSS_MONITORING_BUSY_TIMEOUT_MS", 5_000
            ),
            monitoring_retention_days=_integer(
                values, "ACSS_MONITORING_RETENTION_DAYS", 0
            ),
            monitoring_retention_batch_size=_integer(
                values, "ACSS_MONITORING_RETENTION_BATCH_SIZE", 1_000
            ),
            monitoring_shutdown_timeout_seconds=timeout,
            cors_allowed_origins=cls.cors_origins_from_environment(values),
        )

    def validate(self) -> ACSSSettings:
        """Validate mode, security, model selection, and monitoring bounds."""
        if self.environment not in {"development", "test", "staging", "production"}:
            raise ConfigurationError(
                "ACSS_ENVIRONMENT must be development, test, staging, or production"
            )
        if self.classifier_mode not in {
            None, "development", "mlflow", "development_candidate"
        }:
            raise ConfigurationError(
                "ACSS_CLASSIFIER_MODE must be development, mlflow, or development_candidate"
            )
        if self.environment in {"staging", "production"}:
            if self.classifier_mode != "mlflow":
                raise ConfigurationError(
                    "Production requires an explicitly configured MLflow classifier"
                )
            if self.monitoring_api_key is None or len(self.monitoring_api_key) < 32:
                raise ConfigurationError(
                    "Production monitoring requires a configured API key"
                )
        if self.classifier_mode == "mlflow":
            if not self.model_name or (self.model_version is None) == (self.model_alias is None):
                raise ConfigurationError(
                    "MLflow mode requires a model name and exactly one version or alias"
                )
            if self.model_alias is not None and self.model_alias != "champion":
                raise ConfigurationError("MLflow serving only permits the champion alias")
        if self.classifier_mode == "development_candidate":
            if self.environment != "development":
                raise ConfigurationError(
                    "Development candidate mode is available only in development"
                )
            if self.candidate_model_path is None or not self.candidate_model_sha256:
                raise ConfigurationError(
                    "Development candidate mode requires an explicit artifact path and SHA-256"
                )
            if not re.fullmatch(r"[0-9a-fA-F]{64}", self.candidate_model_sha256):
                raise ConfigurationError("ACSS_CANDIDATE_MODEL_SHA256 must be a SHA-256 digest")
        elif self.candidate_model_path is not None or self.candidate_model_sha256 is not None:
            raise ConfigurationError(
                "Candidate artifact settings require development_candidate mode"
            )
        if not 1 <= self.monitoring_busy_timeout_ms <= 30_000:
            raise ConfigurationError(
                "ACSS_MONITORING_BUSY_TIMEOUT_MS must be between 1 and 30000"
            )
        if not 0 <= self.monitoring_retention_days <= 36_500:
            raise ConfigurationError(
                "ACSS_MONITORING_RETENTION_DAYS must be between 0 and 36500"
            )
        if not 1 <= self.monitoring_retention_batch_size <= 10_000:
            raise ConfigurationError(
                "ACSS_MONITORING_RETENTION_BATCH_SIZE must be between 1 and 10000"
            )
        if not 0.0 <= self.monitoring_shutdown_timeout_seconds <= 60.0:
            raise ConfigurationError(
                "ACSS_MONITORING_SHUTDOWN_TIMEOUT_SECONDS must be between 0 and 60"
            )
        for origin in self.cors_allowed_origins:
            parsed = urlsplit(origin)
            if (
                origin == "*"
                or parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.path
                or parsed.query
                or parsed.fragment
            ):
                raise ConfigurationError(
                    "ACSS_CORS_ALLOWED_ORIGINS must contain explicit HTTP(S) origins"
                )
        return self


def get_settings() -> ACSSSettings:
    """Return validated current process settings (no module-level secret cache)."""
    return ACSSSettings.from_environment().validate()
