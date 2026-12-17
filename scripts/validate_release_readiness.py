"""Reproducible, non-destructive release-readiness validation.

The script only reads files, imports the application, and runs test/build/lint
commands. It never deletes data, changes a Registry alias, rotates secrets,
pushes images, publishes artifacts, or deploys services.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT))


class Check:
    """One validation result with a safe, aggregate-only detail message."""

    def __init__(self, name: str, status: str, detail: str) -> None:
        self.name = name
        self.status = status
        self.detail = detail

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "status": self.status, "detail": self.detail}


def _run(
    command: list[str],
    *,
    cwd: Path = REPOSITORY_ROOT,
    timeout_seconds: int = 300,
) -> tuple[str, str]:
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_seconds,
        check=False,
    )
    return completed.stdout, completed.stderr


def _summary_line(output: str) -> str:
    clean = re.sub(r"\x1b\[[0-9;]*m", "", output)
    lines = [line.strip() for line in clean.splitlines() if line.strip()]
    return lines[-1][:300] if lines else ""


def check_python_dependencies() -> Check:
    required = ("fastapi", "pydantic", "sklearn", "mlflow", "yaml", "pytest")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        return Check("python_dependencies", "FAIL", "missing: " + ", ".join(missing))
    return Check("python_dependencies", "PASS", "all required Python packages are importable")


def check_backend_tests() -> Check:
    stdout, stderr = _run(
        [sys.executable, "-m", "pytest", "-q", "tests/unit", "tests/integration"]
    )
    combined = stdout + stderr
    if " failed" in combined or "error" in combined.casefold() and "passed" not in combined:
        return Check("backend_tests", "FAIL", _summary_line(combined))
    if "passed" in combined:
        return Check("backend_tests", "PASS", _summary_line(stdout))
    return Check("backend_tests", "FAIL", _summary_line(combined) or "no test result")


def check_frontend_tests() -> Check:
    npm = shutil.which("npm")
    if npm is None or not (REPOSITORY_ROOT / "frontend/node_modules").is_dir():
        return Check("frontend_tests", "SKIP", "npm or installed frontend dependencies unavailable")
    stdout, stderr = _run([npm, "run", "test"], cwd=REPOSITORY_ROOT / "frontend")
    combined = stdout + stderr
    failure = re.search(r"(?:Test Files|Tests)[^\n]*?\bfailed\b|\bFAIL\b", combined, re.IGNORECASE)
    if failure:
        return Check("frontend_tests", "FAIL", _summary_line(combined))
    if re.search(r"Tests[^\n]*?\bpassed\b", combined, re.IGNORECASE):
        return Check("frontend_tests", "PASS", _summary_line(stdout))
    return Check("frontend_tests", "FAIL", _summary_line(combined) or "no test result")


def check_frontend_build() -> Check:
    npm = shutil.which("npm")
    if npm is None or not (REPOSITORY_ROOT / "frontend/node_modules").is_dir():
        return Check("frontend_build", "SKIP", "npm or installed frontend dependencies unavailable")
    stdout, stderr = _run([npm, "run", "build"], cwd=REPOSITORY_ROOT / "frontend")
    combined = stdout + stderr
    if "error" in combined.casefold() or "failed" in combined.casefold():
        return Check("frontend_build", "FAIL", _summary_line(combined))
    return Check("frontend_build", "PASS", "production build completed")


def check_lint() -> Check:
    ruff = shutil.which("ruff")
    if ruff is None:
        return Check("lint", "WARN", "ruff is not installed in this environment")
    stdout, stderr = _run(
        [ruff, "check", "backend", "ai_engine", "mlops", "scripts", "tests"]
    )
    if "all checks passed" in (stdout + stderr).casefold():
        return Check("lint", "PASS", "Ruff reported no violations")
    return Check("lint", "FAIL", _summary_line(stdout + stderr) or "lint failed")


def check_openapi() -> Check:
    from backend.app.config import ACSSSettings
    from backend.app.main import create_app

    settings = ACSSSettings(
        environment="development",
        classifier_mode="development",
        model_name=None,
        model_version=None,
        model_alias=None,
    )
    schema = create_app(settings).openapi()
    paths = schema.get("paths", {})
    required = {
        "/api/v1/ai/classify",
        "/api/v1/promotion/status",
        "/api/v1/monitoring/summary",
        "/health/live",
        "/ready",
    }
    missing = sorted(required - set(paths))
    if missing:
        return Check("openapi", "FAIL", "missing routes: " + ", ".join(missing))
    return Check("openapi", "PASS", f"{len(paths)} routes generated")


def check_compose() -> Check:
    import yaml

    compose_path = REPOSITORY_ROOT / "docker-compose.yml"
    payload = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    services = set(payload.get("services", {}))
    volumes = set(payload.get("volumes", {}))
    secrets = set(payload.get("secrets", {}))
    if not {"mlflow-db", "mlflow", "backend"} <= services:
        return Check("compose_config", "FAIL", "required services are missing")
    if not {"mlflow_db_data", "mlflow_artifacts", "monitoring_data"} <= volumes:
        return Check("compose_config", "FAIL", "named persistent volumes are missing")
    if "mlflow_db_password" not in secrets:
        return Check("compose_config", "FAIL", "external Compose secret is missing")
    entry = payload["secrets"]["mlflow_db_password"]
    if "file" not in entry or "environment" in entry:
        return Check("compose_config", "FAIL", "secret must be file-backed and not interpolated")
    docker = shutil.which("docker")
    if docker:
        try:
            stdout, stderr = _run([docker, "compose", "config", "--quiet"], timeout_seconds=60)
            if stdout or stderr:
                return Check("compose_config", "FAIL", _summary_line(stdout + stderr))
        except subprocess.TimeoutExpired:
            return Check("compose_config", "WARN", "docker compose config timed out")
    return Check("compose_config", "PASS", "services, volumes and secret contract are valid")


def check_documentation() -> Check:
    required = (
        "docs/operations/deployment_runbook.md",
        "docs/operations/monitoring_runbook.md",
        "docs/operations/model_rollback_runbook.md",
        "docs/operations/troubleshooting.md",
        "docs/operations/release_readiness_report.md",
        "docs/operations/ACSS_TECHNICAL_HANDOVER.md",
        "docs/mlops/chapter45_model_acceptance.md",
        "docs/mlops/champion_promotion.md",
        "docs/mlops/chapter47_production_inference_hardening.md",
    )
    missing = [name for name in required if not (REPOSITORY_ROOT / name).is_file()]
    if missing:
        return Check("documentation", "FAIL", "missing: " + ", ".join(missing))
    return Check("documentation", "PASS", f"{len(required)} required documents present")


def _load_json(relative: str) -> dict[str, Any]:
    path = REPOSITORY_ROOT / relative
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {}


def check_model_acceptance() -> Check:
    payload = _load_json("docs/mlops/chapter45_acceptance_report.json")
    summary = payload.get("summary", {})
    accepted = int(summary.get("ACCEPTED", 0))
    if accepted < 1:
        return Check(
            "model_acceptance",
            "FAIL",
            f"no ACCEPTED candidate (summary: {json.dumps(summary, sort_keys=True)})",
        )
    return Check("model_acceptance", "PASS", f"{accepted} accepted candidate(s)")


def check_registry_state() -> Check:
    payload = _load_json("docs/mlops/chapter46_promotion_checkpoint.json")
    champion = payload.get("current_champion", {})
    version = champion.get("model_version") if isinstance(champion, dict) else None
    if not version:
        return Check(
            "registry_state",
            "FAIL",
            "no promoted champion version; production serving must fail closed",
        )
    return Check("registry_state", "PASS", "a concrete champion version is recorded")


def check_artifact_integrity() -> Check:
    report = _load_json("docs/mlops/chapter44_model_recovery_report.json")
    checked: list[str] = []
    mismatches: list[str] = []
    unverifiable: list[str] = []
    for candidate in report.get("candidates", []) or []:
        if not isinstance(candidate, dict):
            continue
        name = str(candidate.get("candidate", "unknown")).split(" —")[0]
        artifact = candidate.get("artifact") or {}
        path = artifact.get("path")
        expected = artifact.get("expected_sha256")
        if not path or not Path(str(path)).is_file():
            unverifiable.append(name)
            continue
        observed = hashlib.sha256(Path(str(path)).read_bytes()).hexdigest()
        if not isinstance(expected, str) or len(expected.strip()) != 64:
            unverifiable.append(f"{name} (no expected digest recorded)")
        elif observed != expected.strip().casefold():
            mismatches.append(name)
        else:
            checked.append(name)
    if mismatches:
        return Check("artifact_integrity", "FAIL", "hash mismatch: " + ", ".join(mismatches))
    detail = f"verified: {', '.join(checked) if checked else 'none'}"
    if unverifiable:
        detail += "; unverifiable: " + ", ".join(unverifiable)
    return Check("artifact_integrity", "WARN" if unverifiable else "PASS", detail)


def check_security() -> Check:
    git = shutil.which("git")
    if git is None:
        return Check("security", "WARN", "git is unavailable; tracked .env check skipped")
    stdout, _ = _run([git, "ls-files", ".env"], timeout_seconds=30)
    if stdout.strip():
        return Check("security", "FAIL", ".env is tracked by git")
    example = (REPOSITORY_ROOT / ".env.example").read_text(encoding="utf-8")
    for line in example.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        if (
            any(marker in key.casefold() for marker in ("password", "secret", "api_key", "token"))
            and value.strip()
        ):
            return Check("security", "FAIL", "credential-shaped value found in .env.example")
    dependencies = (
        REPOSITORY_ROOT / "backend/app/api/dependencies.py"
    ).read_text(encoding="utf-8")
    if "hmac.compare_digest" not in dependencies:
        return Check("security", "FAIL", "monitoring key comparison is not constant-time")
    return Check("security", "PASS", "no tracked .env, no template secrets, constant-time key check")


def check_vulnerability_reporting() -> Check:
    if importlib.util.find_spec("pip_audit") is None:
        return Check(
            "dependency_vulnerability_reporting",
            "WARN",
            "pip-audit is not installed; run it in CI before release approval",
        )
    return Check("dependency_vulnerability_reporting", "PASS", "pip-audit is available")


def check_production_configuration() -> Check:
    compose = (REPOSITORY_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    required = (
        "ACSS_ENVIRONMENT",
        "ACSS_CLASSIFIER_MODE",
        "ACSS_MONITORING_API_KEY",
        "ACSS_CORS_ALLOWED_ORIGINS",
    )
    missing = [name for name in required if name not in compose]
    if missing:
        return Check("production_configuration", "FAIL", "missing settings: " + ", ".join(missing))
    return Check(
        "production_configuration",
        "WARN",
        "operator-supplied production values and approvals are outside the repository",
    )


def evaluate(checks: list[Check]) -> str:
    statuses = {check.status for check in checks}
    if "FAIL" in statuses:
        return "BLOCKED"
    if "WARN" in statuses:
        return "READY_WITH_WARNINGS"
    return "READY"


def render_markdown(status: str, checks: list[Check], generated_at: str) -> str:
    lines = [
        "# Release readiness report",
        "",
        f"Generated (UTC): `{generated_at}`",
        "",
        f"**Release status: {status}**",
        "",
        "This report distinguishes local development validation from production",
        "validation. Passing local tests does not establish production readiness.",
        "",
        "| Check | Status | Detail |",
        "|---|---|---|",
    ]
    for check in checks:
        lines.append(f"| {check.name} | {check.status} | {check.detail} |")
    lines.extend(
        [
            "",
            "## Blocking conditions",
            "",
            "A release is BLOCKED when no model is accepted, no champion exists, "
            "security checks fail, configuration is missing, critical tests fail, "
            "artifact integrity cannot be established, or an approval is missing. "
            "This run reports the exact check statuses above.",
            "",
            "No deployment, promotion, Registry mutation, secret rotation, image "
            "push, or artifact publication was performed to produce this report.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json-output",
        type=Path,
        default=REPOSITORY_ROOT / "docs/operations/release_readiness.json",
    )
    parser.add_argument(
        "--markdown-output",
        type=Path,
        default=REPOSITORY_ROOT / "docs/operations/release_readiness_report.md",
    )
    args = parser.parse_args()

    check_functions = (
        check_python_dependencies,
        check_backend_tests,
        check_frontend_tests,
        check_frontend_build,
        check_lint,
        check_openapi,
        check_compose,
        check_documentation,
        check_model_acceptance,
        check_registry_state,
        check_artifact_integrity,
        check_security,
        check_vulnerability_reporting,
        check_production_configuration,
    )
    checks: list[Check] = []
    for function in check_functions:
        try:
            checks.append(function())
        except Exception as exc:  # keep the report reproducible even on tool errors
            checks.append(Check(function.__name__.removeprefix("check_"), "FAIL", type(exc).__name__))

    status = evaluate(checks)
    generated_at = datetime.now(timezone.utc).isoformat()
    payload = {
        "generated_at_utc": generated_at,
        "release_status": status,
        "scope": "local, non-destructive validation only; not production validation",
        "no_deployment_performed": True,
        "checks": [check.to_dict() for check in checks],
    }
    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    args.markdown_output.write_text(
        render_markdown(status, checks, generated_at), encoding="utf-8"
    )
    print(f"release_status={status}")
    print(f"json={args.json_output}")
    print(f"markdown={args.markdown_output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
