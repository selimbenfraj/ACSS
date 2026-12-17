# Troubleshooting

## Backend unavailable

- Check `docker compose ps` and `docker compose logs --tail 100 backend`.
- `GET /health/live` distinguishes process liveness from model readiness.
- `GET /ready` failing in `mlflow` mode is expected when no approved champion
  exists; do not switch to dummy inference in production.

## Frontend connection errors

- Confirm `VITE_API_BASE_URL` (development default `http://localhost:8000`).
- Confirm CORS allows the browser origin via `ACSS_CORS_ALLOWED_ORIGINS`.
- The frontend marks development dummy results as fictitious; it must not be
  interpreted as a production prediction.

## MLflow unavailable

- Inspect `docker compose logs --tail 100 mlflow mlflow-db` without printing
  secrets.
- Check `http://localhost:5000/health`.
- Verify the DB health check and that `MLFLOW_TRACKING_URI` points to the
  intended service; do not reset the database or volumes.

## PostgreSQL unavailable

- Check `docker compose exec -T mlflow-db pg_isready -U <user> -d <db>`.
- Verify the external secret file is mounted at
  `/run/secrets/mlflow_db_password` (check mount destination only, never its
  contents).
- Do not recreate `mlflow_db_data`.

## Invalid model artifact

- Artifact loading fails closed on format, hash, trust-type, signature, or
  contract mismatch.
- Use `verify_artifact_integrity` with the expected SHA-256 and
  `check_dependency_compatibility` with recorded version tags.
- Never disable the trusted skops allowlist or use joblib pickle loading as a
  workaround.

## Registry resolution failure

- `resolve_classification_model` accepts exactly one explicit version or alias
  and never selects the latest version automatically.
- Confirm the champion alias resolves to a `READY` version with matching run,
  fingerprints, and Chapter 35 promotion evidence.
- Production mode has no dummy fallback; do not bypass the gate.

## Authentication failure

- Monitoring 503 means no key is configured; 401 means the supplied key is
  invalid. The value is never logged or echoed.
- In staging/production, a missing key is a configuration error, not a reason
  to open endpoints.
