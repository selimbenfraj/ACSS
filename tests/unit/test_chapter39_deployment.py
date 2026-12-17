from __future__ import annotations

import json
from pathlib import Path
import re

import pytest
import yaml

from scripts import deploy_backend_compose as deployment


ROOT = Path(__file__).resolve().parents[2]
SHA = "a" * 40


def _workflow(path: str) -> dict:
    return yaml.load((ROOT / path).read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def test_backend_dockerfile_is_minimal_non_root_and_readiness_checked():
    dockerfile = (ROOT / "backend/Dockerfile").read_text(encoding="utf-8")
    assert "FROM ${PYTHON_IMAGE} AS builder" in dockerfile
    assert "FROM ${PYTHON_IMAGE} AS runtime" in dockerfile
    assert "USER 10001:10001" in dockerfile
    assert "EXPOSE 8000" in dockerfile
    assert '"uvicorn", "backend.app.main:app"' in dockerfile
    assert "STOPSIGNAL SIGTERM" in dockerfile
    assert "/ready" in dockerfile
    assert "COPY .env" not in dockerfile
    assert "COPY data" not in dockerfile
    assert "COPY checkpoints" not in dockerfile
    assert "COPY .mlflow" not in dockerfile
    assert "COPY mlops/evaluation/acceptance.py" in dockerfile
    assert "COPY mlops/evaluation/__init__.py" not in dockerfile


def test_dockerignore_allows_only_backend_runtime_sources_and_no_private_inputs():
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    active = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    assert active[0] == "**"
    assert "!backend/app/**" in active
    assert "!ai_engine/classification/**" in active
    assert "!mlops/mlflow/**" in active
    assert "!requirements-mlops.txt" in active
    assert "!mlops/mlflow_server_entrypoint.py" in active
    assert "!mlops/evaluation/acceptance.py" in active
    assert not any(re.fullmatch(r"!?\.env(?:/\*\*)?", line) for line in active)
    assert not any(line.startswith("!data") or line.startswith("!checkpoints") for line in active)
    assert not any("models" in line and line.startswith("!") for line in active)
    assert "**/__pycache__" in active
    assert "**/*.py[cod]" in active


def test_compose_preserves_mlflow_services_and_adds_private_backend_service():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert {"mlflow-db", "mlflow", "backend"} <= set(compose["services"])
    assert {"mlflow_db_data", "mlflow_artifacts", "monitoring_data"} <= set(
        compose["volumes"]
    )
    backend = compose["services"]["backend"]
    assert backend["build"]["dockerfile"] == "backend/Dockerfile"
    assert backend["depends_on"]["mlflow"]["condition"] == "service_healthy"
    assert backend["environment"]["MLFLOW_TRACKING_URI"].endswith("http://mlflow:5000}")
    assert "localhost" not in backend["environment"]["MLFLOW_TRACKING_URI"]
    assert backend["ports"] == ["127.0.0.1:${ACSS_BACKEND_PORT:-8000}:8000"]
    assert "/ready" in backend["healthcheck"]["test"][-1]
    assert backend["environment"]["ACSS_MONITORING_DB"].startswith("/var/lib/")
    assert "monitoring_data:/var/lib/acss-monitoring" in backend["volumes"]
    assert "ports" not in compose["services"]["mlflow-db"]


def test_backend_runtime_dependencies_are_pinned_and_exclude_development_tools():
    requirements = (ROOT / "backend/requirements.txt").read_text(encoding="utf-8")
    assert "-r ../requirements-mlops.txt" in requirements
    assert "fastapi==0.162.2" in requirements
    assert "uvicorn==0.54.0" in requirements
    assert "skops==0.16.0" in requirements
    assert not re.search(r"(?im)^\s*(pytest|ruff|mypy|jupyter)\b", requirements)


def test_ci_covers_expected_jobs_and_never_publishes_image():
    workflow = _workflow(".github/workflows/ci.yml")
    assert workflow["on"]["push"]["branches"] == ["Aziz", "main"]
    assert workflow["on"]["pull_request"]["branches"] == ["main"]
    jobs = workflow["jobs"]
    assert {
        "code-quality", "dependencies", "unit-tests", "integration-tests",
        "model-validation", "docker-build",
    } <= set(jobs)
    assert workflow["permissions"] == {"contents": "read"}
    assert jobs["model-validation"]["uses"] == "./.github/workflows/model_validation.yml"
    docker_job = jobs["docker-build"]
    build = next(step for step in docker_job["steps"] if step.get("uses") == "docker/build-push-action@v6")
    assert build["with"]["push"] is False or build["with"]["push"] == "false"
    assert build["with"]["load"] is True or build["with"]["load"] == "true"
    assert not any("docker/login-action" in str(step.get("uses", "")) for step in docker_job["steps"])
    assert "10001:10001" in str(docker_job["steps"])
    assert "/ready" in str(docker_job["steps"])


def test_model_validation_is_reusable_and_runs_without_real_data_or_services():
    workflow = _workflow(".github/workflows/model_validation.yml")
    assert "workflow_call" in workflow["on"]
    assert "workflow_dispatch" in workflow["on"]
    assert "push" not in workflow["on"]
    run_text = str(workflow["jobs"]["model-validation"]["steps"])
    assert "requirements-mlops-dev.txt" in run_text
    assert "backend/requirements.txt" in run_text
    assert "tests/unit/test_acceptance_gate.py" in run_text
    assert "tests/unit/test_controlled_registry_promotion.py" in run_text
    assert "tests/unit/test_chapter38_reliability.py" in run_text
    assert "tests/integration" not in run_text


def test_cd_is_manual_protected_and_requires_validated_commit_and_approval():
    workflow = _workflow(".github/workflows/deploy.yml")
    assert set(workflow["on"]) == {"workflow_dispatch"}
    job = workflow["jobs"]["deploy"]
    assert "self-hosted" in job["runs-on"]
    assert "environment" in job
    assert workflow["permissions"]["actions"] == "read"
    assert workflow["permissions"]["deployments"] == "read"
    assert workflow["permissions"]["administration"] == "read"
    body = (ROOT / ".github/workflows/deploy.yml").read_text(encoding="utf-8")
    assert "required_reviewers" in body
    assert "listWorkflowRuns" in body
    assert "ACSS_MONITORING_API_KEY" in body
    assert "ACSS_MODEL_NAME" in body
    assert "immutable model version" in body
    assert "VALIDATED_BRANCH" in body
    assert "production deployment requires" in body.casefold()
    assert "docker push" not in body
    assert "docker login" not in body
    assert "docker compose down" not in body


def test_environment_example_is_development_only_and_contains_no_production_credentials():
    example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "ACSS_ENVIRONMENT=development" in example
    assert "ACSS_CLASSIFIER_MODE=development" in example
    assert "ACSS_DOCKER_MLFLOW_TRACKING_URI=http://mlflow:5000" in example
    assert "ACSS_MONITORING_API_KEY=" in example
    assert "MLFLOW_DB_PASSWORD=" not in example
    assert "ACSS_MODEL_VERSION=" in example and "ACSS_MODEL_ALIAS=" in example
    assert ".env" in (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".deployment/" in (ROOT / ".gitignore").read_text(encoding="utf-8")
    ci_requirements = (ROOT / "requirements-ci.txt").read_text(encoding="utf-8")
    assert "requirements-mlops-dev.txt" in ci_requirements
    assert "pandas==2.2.3" in ci_requirements
    assert "jupyter" not in ci_requirements.casefold()


def test_staging_requires_mlflow_mode_and_monitoring_key(monkeypatch):
    from backend.app.api.dependencies import validate_monitoring_auth_configuration

    monkeypatch.setenv("ACSS_ENVIRONMENT", "staging")
    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "development")
    monkeypatch.setenv("ACSS_MONITORING_API_KEY", "x" * 40)
    with pytest.raises(RuntimeError, match="MLflow classifier"):
        validate_monitoring_auth_configuration()

    monkeypatch.setenv("ACSS_CLASSIFIER_MODE", "mlflow")
    monkeypatch.setenv("ACSS_MONITORING_API_KEY", "short")
    with pytest.raises(RuntimeError, match="API key"):
        validate_monitoring_auth_configuration()

    monkeypatch.setenv("ACSS_MONITORING_API_KEY", "x" * 40)
    monkeypatch.setenv("ACSS_MODEL_NAME", "synthetic-staging-test-model")
    monkeypatch.setenv("ACSS_MODEL_ALIAS", "champion")
    validate_monitoring_auth_configuration()


def test_staging_monitoring_endpoint_rejects_missing_authentication(monkeypatch):
    from fastapi import HTTPException

    from backend.app.api.dependencies import require_monitoring_auth

    monkeypatch.setenv("ACSS_ENVIRONMENT", "staging")
    monkeypatch.setenv("ACSS_MONITORING_API_KEY", "s" * 40)
    with pytest.raises(HTTPException) as exc_info:
        require_monitoring_auth(None)
    assert exc_info.value.status_code == 401


def test_image_reference_requires_full_sha():
    assert deployment.image_reference(SHA) == f"acss-backend:{SHA}"
    with pytest.raises(deployment.DeploymentError):
        deployment.image_reference("abc123")


def test_image_metadata_must_match_commit_sha(monkeypatch):
    monkeypatch.setattr(
        deployment,
        "_run",
        lambda command, **kwargs: json.dumps(
            {"org.opencontainers.image.revision": SHA}
        ),
    )
    deployment._verify_local_image(f"acss-backend:{SHA}", SHA)
    with pytest.raises(deployment.DeploymentError, match="revision label"):
        deployment._verify_local_image(f"acss-backend:{'b' * 40}", "b" * 40)


def test_compose_management_is_scoped_to_acss_backend_without_dependencies(monkeypatch, tmp_path):
    observed: list[tuple[list[str], dict[str, str] | None]] = []

    def record(command: list[str], *, env: dict[str, str] | None = None) -> str:
        observed.append((command, env))
        return ""

    monkeypatch.setattr(deployment, "_run", record)
    compose_file = tmp_path / "docker-compose.yml"
    deployment._compose_up(compose_file, f"acss-backend:{SHA}")
    command, env = observed[0]
    assert command[:5] == [
        "docker", "compose", "--project-name", "acss", "-f"
    ]
    assert "--no-deps" in command
    assert command[-1] == "backend"
    assert env is not None and env["ACSS_BACKEND_IMAGE"] == f"acss-backend:{SHA}"


def test_failed_deployment_restores_previous_image_without_erasing_state(monkeypatch, tmp_path):
    previous = {"image": f"acss-backend:{'b' * 40}", "commit_sha": "b" * 40}
    state_file = tmp_path / "backend.json"
    state_file.write_text(
        json.dumps(
            {
                "current": previous,
                "previous": None,
                "current_config": deployment._runtime_model_config(),
                "previous_config": None,
            }
        ),
        encoding="utf-8",
    )
    up_calls: list[str] = []
    health_results = iter([False, True])
    failures: list[tuple[str, str]] = []
    monkeypatch.setattr(deployment, "_verify_local_image", lambda *args: None)
    monkeypatch.setattr(
        deployment,
        "_compose_up",
        lambda compose, image, **kwargs: up_calls.append(image),
    )
    monkeypatch.setattr(deployment, "_wait_ready", lambda *args: next(health_results))
    monkeypatch.setattr(
        deployment,
        "_save_failure",
        lambda path, *, action, commit_sha: failures.append((action, commit_sha)),
    )

    with pytest.raises(deployment.DeploymentError, match="previous Backend image was restored"):
        deployment.deploy(
            image=f"acss-backend:{SHA}",
            commit_sha=SHA,
            compose_file=tmp_path / "compose.yml",
            state_file=state_file,
            health_url="http://127.0.0.1:8000/ready",
            timeout_seconds=10,
        )

    assert up_calls == [f"acss-backend:{SHA}", previous["image"]]
    assert failures == [("deploy", SHA)]
    assert json.loads(state_file.read_text(encoding="utf-8"))["current"] == previous


def test_state_recording_failure_restores_previous_image(monkeypatch, tmp_path):
    previous = {"image": f"acss-backend:{'b' * 40}", "commit_sha": "b" * 40}
    config = deployment._runtime_model_config()
    state_file = tmp_path / "backend.json"
    state_file.write_text(
        json.dumps(
            {
                "current": previous,
                "previous": None,
                "current_config": config,
                "previous_config": None,
            }
        ),
        encoding="utf-8",
    )
    up_calls: list[str] = []
    monkeypatch.setattr(deployment, "_verify_local_image", lambda *args: None)
    monkeypatch.setattr(
        deployment,
        "_compose_up",
        lambda compose, image, **kwargs: up_calls.append(image),
    )
    monkeypatch.setattr(deployment, "_wait_ready", lambda *args: True)
    monkeypatch.setattr(
        deployment,
        "_write_json_atomic",
        lambda *args: (_ for _ in ()).throw(deployment.DeploymentError("state write failed")),
    )
    monkeypatch.setattr(deployment, "_save_failure", lambda *args, **kwargs: None)

    with pytest.raises(deployment.DeploymentError, match="previous Backend image was restored"):
        deployment.deploy(
            image=f"acss-backend:{SHA}",
            commit_sha=SHA,
            compose_file=tmp_path / "compose.yml",
            state_file=state_file,
            health_url="http://127.0.0.1:8000/ready",
            timeout_seconds=10,
        )

    assert up_calls == [f"acss-backend:{SHA}", previous["image"]]
    assert json.loads(state_file.read_text(encoding="utf-8"))["current"] == previous


def test_rollback_requires_recorded_previous_version(monkeypatch, tmp_path):
    target_config = deployment._runtime_model_config()
    state_file = tmp_path / "backend.json"
    state_file.write_text(
        json.dumps(
            {
                "current": {"image": f"acss-backend:{SHA}", "commit_sha": SHA},
                "previous": {"image": f"acss-backend:{'b' * 40}", "commit_sha": "b" * 40},
                "current_config": target_config,
                "previous_config": target_config,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(deployment, "_verify_local_image", lambda *args: None)
    compose_calls: list[tuple[tuple, dict]] = []
    monkeypatch.setattr(
        deployment,
        "_compose_up",
        lambda *args, **kwargs: compose_calls.append((args, kwargs)),
    )
    monkeypatch.setattr(deployment, "_wait_ready", lambda *args: True)
    monkeypatch.setattr(deployment, "_write_json_atomic", lambda path, value: state_file.write_text(json.dumps(value)))

    deployment.rollback(
        expected_commit_sha="b" * 40,
        compose_file=tmp_path / "compose.yml",
        state_file=state_file,
        health_url="http://127.0.0.1:8000/ready",
        timeout_seconds=10,
    )
    state = json.loads(state_file.read_text(encoding="utf-8"))
    assert state["current"]["commit_sha"] == "b" * 40
    assert state["previous"]["commit_sha"] == SHA
    assert state["last_action"] == "rollback"
    assert compose_calls[0][1]["configuration"] == target_config


def test_rollback_refuses_changed_model_configuration(monkeypatch, tmp_path):
    state_file = tmp_path / "backend.json"
    state_file.write_text(
        json.dumps(
            {
                "current": {"image": f"acss-backend:{SHA}", "commit_sha": SHA},
                "previous": {"image": f"acss-backend:{'b' * 40}", "commit_sha": "b" * 40},
                "current_config": {"ACSS_MODEL_VERSION": "2"},
                "previous_config": {"ACSS_MODEL_VERSION": "1"},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("ACSS_MODEL_VERSION", "3")
    with pytest.raises(deployment.DeploymentError, match="differs from the recorded"):
        deployment.rollback(
            expected_commit_sha="b" * 40,
            compose_file=tmp_path / "compose.yml",
            state_file=state_file,
            health_url="http://127.0.0.1:8000/ready",
            timeout_seconds=10,
        )


def test_atomic_state_write_keeps_json_complete(tmp_path):
    path = tmp_path / ".deployment" / "backend.json"
    deployment._write_json_atomic(path, {"current": None, "previous": None})
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "current": None,
        "previous": None,
    }
    assert list(path.parent.glob("*.tmp")) == []
