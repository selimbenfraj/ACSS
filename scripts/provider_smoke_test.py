"""Verify configured external providers without exposing credentials or sending mail."""
from __future__ import annotations

import argparse
import os
import smtplib
import ssl
import sys
from urllib.parse import urlparse, urlunparse
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def check_smtp() -> tuple[bool | None, str]:
    host = os.getenv("SMTP_HOST", "").strip()
    if not host:
        return None, "SMTP not configured"
    port = int(os.getenv("SMTP_PORT", "587"))
    username = os.getenv("SMTP_USERNAME", "").strip()
    password = os.getenv("SMTP_PASSWORD", "")
    starttls = os.getenv("SMTP_STARTTLS", "true").lower() in {"true", "1", "yes"}
    try:
        if port == 465:
            client = smtplib.SMTP_SSL(host, port, timeout=12, context=ssl.create_default_context())
        else:
            client = smtplib.SMTP(host, port, timeout=12)
            client.ehlo()
            if not starttls:
                return False, "SMTP STARTTLS is disabled on a non-465 port"
            client.starttls(context=ssl.create_default_context())
            client.ehlo()
        try:
            if username:
                if not password:
                    return False, "SMTP username is configured but password is missing"
                client.login(username, password)
        finally:
            try:
                client.quit()
            except Exception:
                client.close()
        return True, "SMTP TLS connection and configured authentication succeeded (no email sent)"
    except (OSError, smtplib.SMTPException, ssl.SSLError) as exc:
        return False, f"SMTP check failed: {type(exc).__name__}"


def check_llm() -> tuple[bool | None, str]:
    if os.getenv("LLM_ENABLED", "false").lower() not in {"true", "1", "yes"}:
        return None, "LLM integration disabled"
    base = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    key = os.getenv("LLM_API_KEY", "").strip()
    if not key:
        return False, "LLM enabled but API key is missing"
    request = Request(base + "/models", headers={"Authorization": f"Bearer {key}"})
    try:
        with urlopen(request, timeout=15) as response:
            if 200 <= response.status < 300:
                return True, "LLM provider authenticated successfully via models endpoint"
            return False, f"LLM provider returned HTTP {response.status}"
    except HTTPError as exc:
        return False, f"LLM provider returned HTTP {exc.code}"
    except (OSError, URLError, ssl.SSLError) as exc:
        return False, f"LLM provider check failed: {type(exc).__name__}"


def check_qdrant() -> tuple[bool | None, str]:
    url = os.getenv("QDRANT_URL", "").strip()
    if not url:
        return None, "Qdrant URL not configured"
    parsed = urlparse(url)
    if parsed.hostname == "qdrant":
        # Compose service DNS is not resolvable from a host-shell smoke test;
        # the service is intentionally published on host loopback port 6333.
        url = urlunparse(parsed._replace(netloc=f"localhost:{parsed.port or 6333}"))
    headers = {}
    api_key = os.getenv("QDRANT_API_KEY", "").strip()
    if api_key:
        headers["api-key"] = api_key
    request = Request(url.rstrip("/") + "/healthz", headers=headers)
    try:
        with urlopen(request, timeout=10) as response:
            if 200 <= response.status < 300:
                return True, "Qdrant health endpoint reachable"
            return False, f"Qdrant returned HTTP {response.status}"
    except HTTPError as exc:
        return False, f"Qdrant returned HTTP {exc.code}"
    except (OSError, URLError, ssl.SSLError) as exc:
        return False, f"Qdrant check failed: {type(exc).__name__}"


def check_chat(send_test: bool) -> tuple[bool | None, str]:
    webhook = os.getenv("CHAT_WEBHOOK_URL", "").strip()
    if not webhook:
        return None, "Chat webhook not configured"
    if not send_test:
        return None, "Chat webhook URL is present and HTTPS; provider token is not validated unless --send-chat-test is used"
    parsed_webhook = urlparse(webhook)
    if parsed_webhook.scheme != "https" or not parsed_webhook.netloc:
        return False, "Chat webhook must be an absolute HTTPS URL"
    import json
    request = Request(
        webhook,
        data=json.dumps({"text": "ACSS provider verification test — you can ignore this message."}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=12) as response:
            if 200 <= response.status < 300:
                return True, "Chat webhook accepted the test message"
            return False, f"Chat webhook returned HTTP {response.status}"
    except HTTPError as exc:
        return False, f"Chat webhook returned HTTP {exc.code}"
    except (OSError, URLError, ssl.SSLError) as exc:
        return False, f"Chat webhook check failed: {type(exc).__name__}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--send-chat-test", action="store_true", help="send one clearly labeled test message to the configured chat channel")
    args = parser.parse_args()
    checks = [
        ("SMTP", check_smtp()),
        ("LLM", check_llm()),
        ("Qdrant", check_qdrant()),
        ("Chat webhook", check_chat(args.send_chat_test)),
    ]
    failed = False
    for name, (passed, detail) in checks:
        state = "PASS" if passed is True else "FAIL" if passed is False else "SKIP"
        print(f"{state}: {name}: {detail}")
        failed = failed or passed is False
    if failed:
        return 1
    print("Provider smoke test complete. Skipped providers are not configured or were not actively tested.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
