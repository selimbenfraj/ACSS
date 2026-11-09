
"""Fail-fast deployment configuration checks; never prints secrets."""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"

# Load the project's .env file before reading environment variables.
load_dotenv(ENV_FILE, override=True)

PLACEHOLDER_MARKERS = (
    "replace",
    "change-me",
    "changeme",
    "example-secret",
    "your-",
)


def is_placeholder(value: str) -> bool:
    return any(marker in value.lower() for marker in PLACEHOLDER_MARKERS)


def valid_url(value: str, allow_local: bool = False) -> bool:
    try:
        parsed = urlparse(value)

        if parsed.scheme not in (
            {"http", "https"} if allow_local else {"https"}
        ):
            return False

        if not parsed.hostname:
            return False

        if parsed.username or parsed.password:
            return False

        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            return False

        if parsed.port is not None and not 1 <= parsed.port <= 65535:
            return False

        if not allow_local and parsed.hostname.lower() in {
            "localhost", "127.0.0.1", "::1"
        }:
            return False

        return True
    except ValueError:
        return False


def validate(allow_local: bool = False) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []

    required = (
        "APP_DB_PASSWORD",
        "MLFLOW_DB_PASSWORD",
        "JWT_SECRET",
        "BOOTSTRAP_ADMIN_EMAIL",
        "BOOTSTRAP_ADMIN_PASSWORD",
        "CORS_ORIGINS",
        "PUBLIC_APP_URL",
    )

    values = {
        key: os.getenv(key, "").strip()
        for key in required
    }

    for key, value in values.items():
        if not value:
            errors.append(f"{key} is required")
        elif is_placeholder(value):
            errors.append(f"{key} still contains a placeholder value")

    if os.getenv("AUTH_REQUIRED", "true").lower() not in {
        "true", "1", "yes"
    }:
        errors.append("AUTH_REQUIRED must be true for deployment")

    for key, minimum in (
        ("APP_DB_PASSWORD", 24),
        ("MLFLOW_DB_PASSWORD", 24),
        ("JWT_SECRET", 48),
        ("BOOTSTRAP_ADMIN_PASSWORD", 14),
    ):
        value = values[key]
        if value and len(value) < minimum:
            errors.append(f"{key} must contain at least {minimum} characters")

    email = values["BOOTSTRAP_ADMIN_EMAIL"]
    if email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        errors.append("BOOTSTRAP_ADMIN_EMAIL must be a valid email address")

    public_url = values["PUBLIC_APP_URL"]
    if public_url and not valid_url(public_url, allow_local):
        errors.append(
            "PUBLIC_APP_URL must be an absolute HTTPS URL "
            "(HTTP is allowed only with --allow-local)"
        )

    origins = [
        item.strip()
        for item in values["CORS_ORIGINS"].split(",")
        if item.strip()
    ]

    if not origins:
        errors.append("CORS_ORIGINS must contain at least one origin")

    for origin in origins:
        if not valid_url(origin, allow_local):
            errors.append(
                "Every CORS_ORIGINS entry must be an absolute HTTPS origin "
                "(HTTP is allowed only with --allow-local)"
            )
            break

    # SMTP checks
    smtp_host = os.getenv("SMTP_HOST", "").strip()
    smtp_user = os.getenv("SMTP_USERNAME", "").strip()
    smtp_password = os.getenv("SMTP_PASSWORD", "")
    smtp_from = os.getenv("SMTP_FROM_EMAIL", "").strip()

    try:
        smtp_port = int(os.getenv("SMTP_PORT", "587"))
        if not 1 <= smtp_port <= 65535:
            raise ValueError
    except ValueError:
        smtp_port = 0
        errors.append("SMTP_PORT must be between 1 and 65535")

    starttls = os.getenv("SMTP_STARTTLS", "true").lower() in {
        "true", "1", "yes"
    }

    if smtp_host:
        if not smtp_from:
            errors.append("SMTP_FROM_EMAIL is required when SMTP is enabled")
        elif not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", smtp_from):
            errors.append("SMTP_FROM_EMAIL must be a valid email address")

        if bool(smtp_user) != bool(smtp_password):
            errors.append("SMTP_USERNAME and SMTP_PASSWORD must be configured together")

        if smtp_port == 465 and starttls:
            warnings.append("SMTP port 465 normally uses implicit TLS; set SMTP_STARTTLS=false")

        if smtp_port not in (0, 465) and not starttls:
            errors.append("SMTP_STARTTLS must be true for SMTP ports other than 465")

    elif smtp_user or smtp_password or smtp_from:
        errors.append("SMTP_HOST is required when other SMTP settings are supplied")
    else:
        warnings.append("SMTP is not configured; outbound email will remain unavailable")

    # Chat webhook checks
    webhook = os.getenv("CHAT_WEBHOOK_URL", "").strip()

    if webhook:
        parsed = urlparse(webhook)
        if parsed.scheme != "https" or not parsed.netloc:
            errors.append("CHAT_WEBHOOK_URL must be an absolute HTTPS URL")
    else:
        warnings.append(
            "CHAT_WEBHOOK_URL is not configured; outbound team chat notifications are unavailable"
        )

    # Optional LLM checks
    if os.getenv("LLM_ENABLED", "false").lower() in {"true", "1", "yes"}:
        if not os.getenv("LLM_API_KEY", "").strip():
            errors.append("LLM_API_KEY is required when LLM_ENABLED=true")

        llm_url = os.getenv(
            "LLM_BASE_URL", "https://api.openai.com/v1"
        ).strip()

        if not valid_url(llm_url, allow_local):
            errors.append("LLM_BASE_URL must be a valid HTTPS URL")

        if not os.getenv("LLM_MODEL", "").strip():
            errors.append("LLM_MODEL is required when LLM_ENABLED=true")

    return errors, warnings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--allow-local",
        action="store_true",
        help="Allow HTTP localhost URLs for local development",
    )
    args = parser.parse_args()

    errors, warnings = validate(args.allow_local)

    for warning in warnings:
        print(f"WARNING: {warning}")

    if errors:
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        return 1

    print(
        "Deployment configuration preflight passed. "
        "Secret values were not displayed or tested against providers."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
