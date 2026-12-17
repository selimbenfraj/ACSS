# Deployment runbook

## Scope

This runbook describes **local release-readiness verification only**. It does not
authorize an external deployment. No champion model is currently accepted or
promoted, so production serving must fail closed.

## Prerequisites

- Python 3.11 or newer and the local `.venv` (see repository `README.md`).
- Node.js/npm for frontend build and tests.
- Docker Desktop with Compose v2 for infrastructure validation.
- An external, file-backed Compose secret at
  `../acss-local-secrets/mlflow_db_password`. Its contents must never be read,
  printed, copied, or stored in the repository.
- Operator-supplied environment values for any staging/production attempt.
  No credentials or deployment URLs are defined in this repository.

## Configuration requirements

Non-secret settings come from the environment/`.env.example`:
`ACSS_ENVIRONMENT`, `ACSS_CLASSIFIER_MODE`, `ACSS_CORS_ALLOWED_ORIGINS`,
`ACSS_MODEL_NAME`, `ACSS_MODEL_VERSION`, `ACSS_MODEL_ALIAS`,
`ACSS_MONITORING_API_KEY`, and MLflow database user/name.

- Development: `ACSS_ENVIRONMENT=development`,
  `ACSS_CLASSIFIER_MODE=development`. The dummy is explicitly labelled
  `acss-synthetic-dummy` and is not production inference.
- Staging/production: explicit environment, `ACSS_CLASSIFIER_MODE=mlflow`,
  exactly one of `ACSS_MODEL_VERSION` or `ACSS_MODEL_ALIAS=champion`, and a
  monitoring API key of at least 32 characters. Missing values fail closed.

## Startup procedure

1. Inspect state before any change: `docker compose ps --all`,
   `docker volume ls`, `docker compose config --services`,
   `docker compose config --volumes`, `docker compose config --quiet`.
2. Build only after review: `docker compose build mlflow` and
   `docker compose build backend`.
3. Start without deleting data: `docker compose up -d --wait mlflow-db mlflow`.
   Backend startup in `mlflow` mode requires an approved champion and will fail
   by design until Chapter 45/46 gate evidence exists.
4. Verify health (below) before considering any traffic.

## Health verification

- `docker compose ps` — services `Up`/`healthy`.
- `docker compose logs --tail 100 mlflow-db mlflow` — no credential values.
- `docker compose exec -T mlflow-db pg_isready -U <user> -d <db>`.
- `Invoke-RestMethod http://localhost:5000/health` → `OK`.
- `Invoke-RestMethod http://localhost:8000/health/live` → `{"status":"live"}`.
- `Invoke-RestMethod http://localhost:8000/ready` → `{"status":"ready"}` (only
  in a configured classifier mode).
- `GET /api/v1/promotion/status` — read-only champion and rollback view.

## Safe shutdown

`docker compose down` stops services and retains all named volumes
(`mlflow_db_data`, `mlflow_artifacts`, `monitoring_data`). Never use
`docker compose down -v`, `docker volume rm`, `docker system prune`, or a
database reset. Model versions and aliases are never deleted by rollback.

## Release validation

Run `.venv\Scripts\python.exe scripts/validate_release_readiness.py`. It writes
`docs/operations/release_readiness.json` and
`docs/operations/release_readiness_report.md`. It is read-only with respect to
data and the Registry.
