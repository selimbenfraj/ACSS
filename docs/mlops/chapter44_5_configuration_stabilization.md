# Chapter 44.5 — Configuration & Regression Stabilization

## Objective and scope

Stabilize configuration, the Compose secret contract, monitoring authentication
contracts, and regression tests after Chapter 44. No model was trained,
downloaded, registered, promoted, or deployed. No persistent data, volume,
MLflow run, artifact, `.env`, or secret value was modified.

## Initial regression failures and root causes

### 1. Compose secret contract

`tests/unit/test_compose_config.py::test_compose_uses_environment_backed_secret_without_uri_interpolation`
failed at `assert compose["secrets"]["mlflow_db_password"]["environment"] == "MLFLOW_DB_PASSWORD"`.

Root cause: the test was stale. `docker-compose.yml` deliberately defines the
secret as an external **file-backed** Compose secret
(`file: ../acss-local-secrets/mlflow_db_password`) mounted read-only at
`/run/secrets/mlflow_db_password`. PostgreSQL consumes it through
`POSTGRES_PASSWORD_FILE`; the MLflow entrypoint reads the same file and builds
the SQLAlchemy URI **in-process** (`mlops/mlflow_server_entrypoint.py`), so the
credential never appears in Compose configuration or the process argument list.
Reverting to an environment-backed secret would have weakened the working
architecture, so the configuration was preserved and the test corrected.

### 2. Monitoring API-key contract

`tests/unit/test_trusted_model_lifecycle.py::test_registry_mode_resolves_once_and_retains_concrete_version`
failed with `ModelResolutionError: Production monitoring requires a configured API key`.

Root cause: the test set `ACSS_CLASSIFIER_MODE=mlflow` but no
`ACSS_ENVIRONMENT`. `ACSSSettings.from_environment()` intentionally defaults an
unspecified environment to `production` when MLflow mode is selected, and
`validate()` correctly requires a monitoring API key of at least 32 characters
there. The obsolete test assumption was that registry mode needs no monitoring
credential. This was a test-fixture problem, not an application regression;
authentication and fail-closed behavior were left intact.

## Changes implemented

- Created root `AGENTS.md` with durable rules for future sessions.
- Updated `tests/unit/test_compose_config.py`: renamed the test to
  `test_compose_uses_file_backed_secret_without_uri_interpolation` and asserted
  the external file-based secret contract (`{"file": "../acss-local-secrets/mlflow_db_password"}`,
  no `environment` key), while retaining URI-interpolation and Dockerfile checks.
- Updated `tests/unit/test_trusted_model_lifecycle.py`: the registry-resolution
  test now supplies a **synthetic** monitoring key so it exercises only
  deterministic alias-to-concrete-version resolution under production settings.
- Added `tests/unit/test_monitoring_auth_contract.py` covering development
  (no key required), staging and production (key required), missing key
  rejected (503), invalid key rejected (401 with `WWW-Authenticate: ApiKey`),
  valid key accepted, short key rejected, and non-disclosure of key values.
- Corrected `README.md` Docker setup: replaced the obsolete
  environment-backed-secret instruction with the file-backed secret contract
  and removed the password-entry PowerShell snippet.
- Cleared the remaining full-scope Ruff debt with behavior-neutral edits:
  removed unused imports in `mlops/evaluation/anomaly_metrics.py`,
  `scripts/01_data_preparation.py`, `scripts/train_demo_classifier.py`, and
  `tests/unit/test_xlmr_mlflow_adapter.py`; removed an unused local in
  `scripts/analyze_classification_improvements.py`; and marked the intentional
  post-`sys.path.insert` imports in `scripts/train_demo_classifier.py` with
  `# noqa: E402`, matching the existing repository convention.

## Security decisions

- Preserved the external file-backed Compose secret; no secret file was read,
  copied, printed, or changed.
- Did not disable or weaken API-key validation in staging/production; the fix
  was in test fixtures, not application code.
- Model lifecycle behavior (alias resolved once, concrete version retained,
  `require_promoted_champion=True`, no dummy fallback) remains unchanged.
- Registry model resolution stays deterministic; no alias was assigned or
  promoted, and production continues to fail closed without an approved champion.

## Configuration contract

- **Development-only**: `ACSS_ENVIRONMENT=development`,
  `ACSS_CLASSIFIER_MODE=development`, empty model selectors,
  `ACSS_MONITORING_API_KEY` optional. The dummy classifier is explicitly
  labelled `acss-synthetic-dummy` and is never production inference.
- **Staging/production mandatory**: explicit `ACSS_ENVIRONMENT`,
  `ACSS_CLASSIFIER_MODE=mlflow`, exactly one of `ACSS_MODEL_VERSION` or
  `ACSS_MODEL_ALIAS=champion`, and `ACSS_MONITORING_API_KEY` of at least 32
  characters. Missing or invalid keys are rejected.
- **Monitoring**: `X-ACSS-Monitoring-Key` header; aggregate-only endpoints;
  payloads are never persisted.
- **MLflow database secret**: external file
  `../acss-local-secrets/mlflow_db_password`, mounted read-only at
  `/run/secrets/mlflow_db_password` in `mlflow-db` and `mlflow`. It is never
  stored in `.env`, interpolated into a database URI, or printed in logs.
  `MLFLOW_DB_USER` and `MLFLOW_DB_NAME` are non-secret settings from the
  environment.
- `.env` is ignored and untracked; `.env.example` contains no password.

## Tests executed and exact results

| Command | Passed | Failed | Skipped |
|---|---:|---:|---:|
| `python -m pytest -q tests/unit/test_compose_config.py::test_compose_uses_file_backed_secret_without_uri_interpolation` | 1 | 0 | 0 |
| `python -m pytest -q tests/unit/test_trusted_model_lifecycle.py::test_registry_mode_resolves_once_and_retains_concrete_version` | 1 | 0 | 0 |
| `python -m pytest -q tests/unit/test_mlflow_recovery.py tests/unit/test_trusted_model_lifecycle.py tests/unit/test_compose_config.py tests/unit/test_monitoring_auth_contract.py tests/unit/test_app_config.py` | 69 | 0 | 0 |
| `python -m pytest -q tests/integration/test_monitoring_api.py` | 4 | 0 | 0 |
| `python -m pytest -q tests/unit` | 434 | 0 | 0 |
| `ruff check tests/unit/test_compose_config.py tests/unit/test_trusted_model_lifecycle.py tests/unit/test_monitoring_auth_contract.py` | all checks passed | 0 | 0 |
| `ruff check backend ai_engine mlops scripts tests` | all checks passed | 0 | 0 |
| `python -m compileall -q backend ai_engine mlops scripts tests` | exit 0 | 0 | 0 |

Ruff 0.9.4 (locally available; CI pins 0.14.10) was used. The 13 pre-existing
full-scope violations documented in Chapter 44 were corrected with
behavior-neutral import/local cleanup, so full-scope Ruff now passes. The full
unit run emitted 14 pre-existing MLflow deprecation warnings.

## Docker / runtime validation (read-only only)

- `docker compose config --quiet` → exit 0; services: `mlflow-db`, `mlflow`, `backend`.
- `docker compose ps --all`: all three containers `Up` and `healthy`; no container was recreated.
- Secret mount present at `/run/secrets/mlflow_db_password` in both `acss-mlflow-db-1` and `acss-mlflow-1` (destination/mode checked; contents never read).
- Environment check without values: `MLFLOW_DB_PASSWORD` absent in the MLflow container; `POSTGRES_PASSWORD` count 0 and `POSTGRES_PASSWORD_FILE` count 1 in the database container.
- Read-only HTTP: MLflow `/health` → `OK`; backend `/health/live` → `{"status":"live"}`; `/ready` → `{"status":"ready"}`.
- Volumes present and unchanged: `acss_mlflow_artifacts`, `acss_mlflow_db_data`, `acss_monitoring_data`.

No `docker compose down -v`, `volume rm`, `system prune`, database reset, or
container recreation was performed.

## Remaining limitations

- Full-scope Ruff now passes; no lint failures remain in the checked scope.
- Docker validation was read-only: no restart, rebuild, or service mutation was
  attempted, so no new deployment claim is made.
- The external secret file's existence was confirmed, but its contents were
  never read or compared.
- No monitoring API key value from a real environment was used or displayed.

## Git state and preservation confirmation

Branch `Aziz`, HEAD `6ee9467` unchanged. All 25 staged CSV deletions remain
staged and untouched. `.env` has no tracked or working-tree change; the external
secret file is unchanged; Docker volumes are intact. No commit, push, history
rewrite, `git reset`, `git clean`, or `git add .` was executed.
