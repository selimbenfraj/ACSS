"""Manually deploy or roll back a validated ACSS Backend image with Compose.

This utility only manages the Compose ``backend`` service. It does not publish
images, touch MLflow Registry state, or remove containers, networks, or volumes.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_STATE_FILE = REPOSITORY_ROOT / ".deployment" / "backend.json"
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


class DeploymentError(RuntimeError):
    """A deployment was rejected or could not be verified safely."""


def image_reference(commit_sha: str) -> str:
    """Return the immutable local tag for a full Git commit SHA."""
    normalized = commit_sha.strip().lower()
    if not COMMIT_RE.fullmatch(normalized):
        raise DeploymentError("commit_sha must be a full 40-character hexadecimal SHA")
    return f"acss-backend:{normalized}"


def _run(command: list[str], *, env: dict[str, str] | None = None) -> str:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )
    except OSError:
        raise DeploymentError("Required Docker command could not be started") from None
    if result.returncode:
        # Docker/Compose stderr may contain expanded environment configuration.
        # Avoid echoing it into CI logs or the terminal.
        raise DeploymentError(f"Docker command failed with exit code {result.returncode}")
    return result.stdout.strip()


def _verify_local_image(image: str, commit_sha: str) -> None:
    expected = image_reference(commit_sha)
    if image != expected:
        raise DeploymentError("Image reference must use the requested immutable ACSS commit tag")
    output = _run(
        ["docker", "image", "inspect", "--format", "{{json .Config.Labels}}", image]
    )
    try:
        labels = json.loads(output)
    except (TypeError, json.JSONDecodeError):
        raise DeploymentError("Image metadata is missing or invalid") from None
    if not isinstance(labels, dict) or labels.get("org.opencontainers.image.revision") != commit_sha:
        raise DeploymentError("Image revision label does not match the requested commit")


def _read_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"current": None, "previous": None}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raise DeploymentError("Deployment state is unreadable; manual reconciliation is required") from None
    if not isinstance(state, dict) or not {"current", "previous"} <= set(state):
        raise DeploymentError("Deployment state is incomplete; manual reconciliation is required")
    for key in ("current", "previous"):
        value = state[key]
        if value is not None and (
            not isinstance(value, dict)
            or not isinstance(value.get("image"), str)
            or not isinstance(value.get("commit_sha"), str)
        ):
            raise DeploymentError("Deployment state is invalid; manual reconciliation is required")
    config_keys = {"current_config", "previous_config"}
    for key in config_keys & set(state):
        value = state[key]
        if value is not None and (
            not isinstance(value, dict)
            or any(not isinstance(k, str) or not isinstance(v, str) for k, v in value.items())
        ):
            raise DeploymentError("Deployment serving configuration is invalid; manual reconciliation is required")
    return state


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".backend-state-",
            suffix=".tmp", delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    except OSError:
        raise DeploymentError("Deployment state could not be recorded") from None
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _write_attempt(path: Path, *, action: str, commit_sha: str, outcome: str) -> None:
    _write_json_atomic(
        path.with_name("backend-last-attempt.json"),
        {
            "action": action,
            "commit_sha": commit_sha,
            "outcome": outcome,
            "timestamp_utc": datetime.now(UTC).isoformat(),
        },
    )


def _runtime_model_config() -> dict[str, str]:
    """Persist only non-secret serving selectors needed to assess rollback fit."""
    keys = (
        "ACSS_ENVIRONMENT",
        "ACSS_CLASSIFIER_MODE",
        "ACSS_MODEL_NAME",
        "ACSS_MODEL_VERSION",
        "ACSS_MODEL_ALIAS",
    )
    return {key: os.getenv(key, "").strip() for key in keys}


def _compose_up(
    compose_file: Path, image: str, *, configuration: dict[str, str] | None = None
) -> None:
    env = os.environ.copy()
    env["ACSS_BACKEND_IMAGE"] = image
    if configuration is not None:
        env.update(configuration)
    _run(
        ["docker", "compose", "--project-name", "acss", "-f", str(compose_file), "up", "-d", "--no-deps", "backend"],
        env=env,
    )


def _compose_stop(compose_file: Path) -> None:
    _run(["docker", "compose", "--project-name", "acss", "-f", str(compose_file), "stop", "backend"])


def _container_id(compose_file: Path) -> str:
    return _run(["docker", "compose", "--project-name", "acss", "-f", str(compose_file), "ps", "-q", "backend"])


def _wait_ready(compose_file: Path, health_url: str, timeout_seconds: int) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            container = _container_id(compose_file)
            if container:
                health = _run(
                    ["docker", "inspect", "--format", "{{.State.Health.Status}}", container]
                )
                if health == "healthy":
                    with urlopen(health_url, timeout=2) as response:
                        if response.status == 200:
                            return True
        except (DeploymentError, URLError, TimeoutError, OSError):
            pass
        time.sleep(2)
    return False


def _running_image(compose_file: Path) -> dict[str, str] | None:
    container = _container_id(compose_file)
    if not container:
        return None
    output = _run(
        [
            "docker", "inspect", "--format",
            "{{.Config.Image}}|{{index .Config.Labels \"org.opencontainers.image.revision\"}}",
            container,
        ]
    )
    image, separator, commit_sha = output.partition("|")
    if not separator or not COMMIT_RE.fullmatch(commit_sha):
        raise DeploymentError(
            "Running Backend has no verifiable commit image; refusing an untracked replacement"
        )
    _verify_local_image(image, commit_sha)
    return {"image": image, "commit_sha": commit_sha}


def _save_failure(state_file: Path, *, action: str, commit_sha: str) -> None:
    try:
        _write_attempt(state_file, action=action, commit_sha=commit_sha, outcome="failed")
    except DeploymentError:
        # Keep the original deployment error primary; state remains unchanged.
        pass


def deploy(
    *, image: str, commit_sha: str, compose_file: Path, state_file: Path,
    health_url: str, timeout_seconds: int,
) -> None:
    expected_image = image_reference(commit_sha)
    if image != expected_image:
        raise DeploymentError("Image reference must match the full requested commit SHA")
    _verify_local_image(image, commit_sha)
    state = _read_state(state_file)
    previous = state.get("current")
    previous_config = state.get("current_config")
    if previous is None:
        running = _running_image(compose_file)
        if running is not None:
            raise DeploymentError(
                "Running Backend is not recorded with its serving configuration; "
                "manual reconciliation is required before replacement"
            )
    if previous is not None:
        _verify_local_image(previous["image"], previous["commit_sha"])
        if previous_config is None:
            raise DeploymentError(
                "Previous serving configuration is unavailable; refusing a non-recoverable deployment"
            )

    try:
        _compose_up(compose_file, image)
        if not _wait_ready(compose_file, health_url, timeout_seconds):
            raise DeploymentError("New Backend image did not become healthy and ready")
        current = {"image": image, "commit_sha": commit_sha}
        _write_json_atomic(
            state_file,
            {
                "current": current,
                "previous": previous,
                "current_config": _runtime_model_config(),
                "previous_config": previous_config,
                "last_action": "deploy",
                "last_result": "succeeded",
                "timestamp_utc": datetime.now(UTC).isoformat(),
            },
        )
    except DeploymentError:
        restored = False
        try:
            if previous is None:
                _compose_stop(compose_file)
            else:
                _compose_up(
                    compose_file,
                    previous["image"],
                    configuration=previous_config,
                )
                restored = _wait_ready(compose_file, health_url, timeout_seconds)
                if not restored:
                    raise DeploymentError("Previous Backend image did not recover readiness")
        except DeploymentError:
            pass
        _save_failure(state_file, action="deploy", commit_sha=commit_sha)
        if previous is None:
            raise DeploymentError("Deployment failed; no previous image was available") from None
        if not restored:
            raise DeploymentError("Deployment and automatic restoration failed; inspect the Backend manually") from None
        raise DeploymentError("Deployment failed; the previous Backend image was restored") from None

    print(f"Backend ready: {image}")


def rollback(
    *, expected_commit_sha: str, compose_file: Path, state_file: Path,
    health_url: str, timeout_seconds: int,
) -> None:
    state = _read_state(state_file)
    current = state.get("current")
    previous = state.get("previous")
    if previous is None or current is None:
        raise DeploymentError("No recorded previous Backend image is available for rollback")
    expected_image = image_reference(expected_commit_sha)
    if previous["commit_sha"] != expected_commit_sha or previous["image"] != expected_image:
        raise DeploymentError("Requested rollback SHA does not match the recorded previous image")
    expected_config = state.get("previous_config")
    if expected_config is None:
        raise DeploymentError("Previous serving configuration is not recorded; refusing rollback")
    if expected_config != _runtime_model_config():
        raise DeploymentError(
            "Current serving configuration differs from the recorded previous configuration"
        )
    _verify_local_image(previous["image"], previous["commit_sha"])
    _verify_local_image(current["image"], current["commit_sha"])
    try:
        _compose_up(
            compose_file,
            previous["image"],
            configuration=expected_config,
        )
        if not _wait_ready(compose_file, health_url, timeout_seconds):
            raise DeploymentError("Rollback image did not become healthy and ready")
        _write_json_atomic(
            state_file,
            {
                "current": previous,
                "previous": current,
                "current_config": expected_config,
                "previous_config": state.get("current_config"),
                "last_action": "rollback",
                "last_result": "succeeded",
                "timestamp_utc": datetime.now(UTC).isoformat(),
            },
        )
    except DeploymentError:
        try:
            _compose_up(
                compose_file,
                current["image"],
                configuration=state.get("current_config"),
            )
            _wait_ready(compose_file, health_url, timeout_seconds)
        except DeploymentError:
            pass
        _save_failure(state_file, action="rollback", commit_sha=expected_commit_sha)
        raise DeploymentError("Rollback failed; the current Backend image restoration was attempted") from None

    print(f"Backend rolled back and ready: {previous['image']}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    deploy_parser = subparsers.add_parser("deploy")
    deploy_parser.add_argument("--image", required=True)
    deploy_parser.add_argument("--commit-sha", required=True)
    rollback_parser = subparsers.add_parser("rollback")
    rollback_parser.add_argument("--commit-sha", required=True, dest="expected_commit_sha")
    for command_parser in (deploy_parser, rollback_parser):
        command_parser.add_argument(
            "--compose-file", type=Path, default=REPOSITORY_ROOT / "docker-compose.yml"
        )
        command_parser.add_argument("--state-file", type=Path, default=DEFAULT_STATE_FILE)
        command_parser.add_argument("--health-url", default="http://127.0.0.1:8000/ready")
        command_parser.add_argument("--timeout-seconds", type=int, default=120)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not 10 <= args.timeout_seconds <= 600:
        print("error: timeout-seconds must be between 10 and 600", file=sys.stderr)
        return 2
    try:
        if args.action == "deploy":
            deploy(
                image=args.image,
                commit_sha=args.commit_sha,
                compose_file=args.compose_file,
                state_file=args.state_file,
                health_url=args.health_url,
                timeout_seconds=args.timeout_seconds,
            )
        else:
            rollback(
                expected_commit_sha=args.expected_commit_sha,
                compose_file=args.compose_file,
                state_file=args.state_file,
                health_url=args.health_url,
                timeout_seconds=args.timeout_seconds,
            )
    except DeploymentError as exc:
        print(f"deployment error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
