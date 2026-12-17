# Chapter 51 final validation record

- Captured: 2026-12-17 04:43 UTC
- Branch: `Aziz`
- HEAD: `6ee94671b216b98c9b6f62169c9581f307784960`
- Data used for experiments: synthetic fixtures only
- Chapter 51 status: `PARTIALLY_COMPLETE`
- Production readiness: `BLOCKED`
- Chapter 52: `NOT_STARTED`

## Validation summary

| Check | Result | Evidence |
|---|---|---|
| Backend unit + integration suite | PASS — 652 passed, 2 skipped, 42 warnings, 249.48 s | Command: `.venv\\Scripts\\python.exe -m pytest --basetemp D:\\acss\\tmp\\pytest-ch51-full-10270e0851fa4c74a334f0ec1c23ce13 tests/unit tests/integration -q` |
| Chapter 51 targeted anomaly tests | PASS — 30 passed, 7.84 s; rerun after alert replay assertion: 30 passed, 7.84 s | Command used fresh basetemp `D:\\acss\\tmp\\pytest-ch51-replay-821259efb3254a1f9fa580da7d89e3dd`; files: `tests/integration/test_anomaly_worker.py`, `test_anomaly_event_processing.py`, `test_anomaly_incident_api.py`, `tests/unit/test_anomaly_detection_core.py`, `test_anomaly_service_taxonomy.py` |
| Frontend unit tests | PASS — 20 passed | `npm.cmd run test` |
| Frontend production build | PASS | `npm.cmd run build` |
| Frontend lint | PASS | `npm.cmd run lint` |
| Frontend/browser E2E | PASS — 8 passed in 11.1 s | `npm.cmd run test:e2e`; local synthetic FastAPI + Vite + Playwright. Development backend only. Logs contained expected monitoring `401` responses and a non-fatal Windows `ConnectionResetError` during connection shutdown; Playwright and the runner exited 0. |
| Ruff Python source | PASS — `ruff check ai_engine backend mlops scripts tests` | No Python-source findings after the Chapter 51 demo script cleanup. |
| Ruff repository root | FAIL — 9 findings remain | Nine notebook findings: unused `numpy` imports in `01_data_exploration.ipynb`, `03_classification_data_engineering.ipynb`, and `04_train_test_split.ipynb`; malformed/empty notebook JSON in `02_data_cleaning.ipynb`, `03_label_analysis.ipynb`, `04_classification_experiments.ipynb`, `05_rag_experiments.ipynb`, `06_anomaly_detection.ipynb`, and `07_model_comparison.ipynb`. Before the focused fix, 10 findings in `scripts/demo_incident_rag_synthetic.py` were `E402` imports and unused imports; those were fixed, and targeted source Ruff then passed. Notebook files were not modified. |
| Python compileall | PASS | `.venv\\Scripts\\python.exe -m compileall -q ai_engine backend mlops scripts tests` |
| pip dependency consistency | PASS | `.venv\\Scripts\\python.exe -m pip check` — no broken requirements |
| OpenAPI generation | PASS — 35 paths; `/api/v1/incidents/worker/status` present | Import-only schema generation; no live server. |
| Alembic fresh SQLite migration | PASS — `0005_anomaly_coverage_service (head)` | New database under `D:\\acss\\tmp`; this does not establish PostgreSQL compatibility. |
| Docker Compose config | PASS — parses | `docker compose config --quiet`; parsing is not runtime validation. |
| Docker Engine/runtime access | PASS (elevated diagnostic) | Sandbox invocation still cannot read `C:\\Users\\Aziz\\.docker\\config.json` or connect to default `npipe:////./pipe/docker_engine`. The supported elevated diagnostic read `desktop-linux` and connected successfully. Existing Compose services reported healthy. No existing service was restarted or altered. |
| Docker Compose configuration | PASS | `docker compose config --quiet` parses successfully with the elevated `desktop-linux` context. This did not build or restart the existing ACSS stack. |
| Isolated PostgreSQL connectivity + migrations | PASS (scope limited) | New container `acss-ch51-pg-de1b33ced628483abaa59197b16c92a4`, local image `postgres:16-alpine`, separate bind storage `D:\\acss\\tmp\\acss-ch51-postgres-de1b33ced628483abaa59197b16c92a4\\data`, loopback port 58527. `pg_isready` succeeded. Alembic upgraded through `0004_anomaly_incidents` then `0005_anomaly_coverage_service (head)`. SQLAlchemy reported dialect `postgresql`; required tables and listed foreign keys were present. This did not touch `acss_mlflow_db_data`. |
| Real worker process restart on isolated PostgreSQL | PARTIAL; Chapter N remains BLOCKED | Two separate OS processes ran `scripts/run_anomaly_worker.py --once`: PID 27904 then PID 41336. The first processed 80 synthetic events. After the persisted heartbeat was aged by 600 seconds and two additional synthetic events were added, the second process increased processed events to 82 and restored heartbeat `AVAILABLE`. This probe produced zero incidents and zero alerts, so it does not establish anomaly/incident/alert persistence or alert deduplication across restart. Worker-status HTTP behavior during the simulated downtime was not verified. |

The previous Windows pytest cleanup `PermissionError` was not reproduced with a fresh `--basetemp` under `D:\\acss\\tmp`. Targeted tests and the complete backend process exited successfully. This establishes that the earlier cleanup error was associated with the prior temp location/ACL, not that all Windows cleanup paths are universally healthy.

## PostgreSQL worker and compatibility findings (blocker-resolution pass)

Docker Desktop is running, but the sandbox identity still cannot read the Docker CLI config or connect through its default engine pipe. An elevated read-only command confirmed that `desktop-linux` is available and can reach the daemon. The existing MLflow database and artifact volumes were inspected by mount name only and were not reused.

A disposable PostgreSQL 16 instance was launched from the already cached image with random credentials stored outside the repository and a new bind-mounted directory. Alembic successfully migrated from `0004_anomaly_incidents` to `0005_anomaly_coverage_service`; SQLAlchemy confirmed PostgreSQL dialect and the expected incident, window, heartbeat, and suggestion tables. No credentials are recorded here.

The first real PostgreSQL worker cycle exposed two portability defects, both fixed in source: (1) an unaligned scope activation caused the worker to round coverage start backward before activation; the worker now advances to the next full window; (2) querying PostgreSQL `JSON == {}` raised `operator does not exist: json = json`; pending windows are now selected using the portable `coverage_status == OPEN_WINDOW` state. The targeted SQLite regression suite passed after these fixes. A subsequent two-process PostgreSQL smoke run verified heartbeat persistence and event-resume counts, but did not create incidents or alerts. Therefore the full restart acceptance scenario remains blocked/incomplete.

## Reproducibility evidence

### Synthetic anomaly challenge v2

Re-running `scripts/evaluate_anomaly_challenge_v2.py` on its synthetic generator reproduced:

- Dataset fingerprint: `804f57afa25290796fc216b614f6d6098888aa45d2b8350ea49a34ddbd880fb5`
- Training rows: 12,080
- Validation-selected method: `COMBINED_IF_AND_EWMA`
- Held-out window test: TP 86, FP 25, FN 35, TN 7,098; precision 0.7748, recall 0.7107, F1 0.7414
- Incident test: 5/6 detected; one missed; median delay 0 windows among detected incidents

This is synthetic benchmark evidence, not a production threshold or generalization claim. The selected method and historical reported values are unchanged.

### Synthetic semantic correlation

Offline E5 re-run used local model revision `4a4cddf9cf6d77a61cc1c73f824ec2127773db85`, 384 dimensions and the same synthetic dataset fingerprint `b8aea48ec6536793f2f9a489dee8262fdf11f1efd80cd9c51bb87d13bce73a97`. CORR-03 remains DBSCAN-only: precision 0.3158, recall 1.0, F1 0.48, 65 incorrect merges. CORR-04 test was precision 0.4, recall 1.0, F1 0.5714, 45 incorrect merges. Operational grouping remains disabled; suggestions require human review.

### skops and MLflow

- The existing v2 skops artifact was loaded through `IsolationForestRuntimeProvider` with its recorded SHA-256 and exact trusted type allowlist `sklearn.tree._tree.Tree`. Hash: `c38d6fe3911ef31aa393be6e2af52f2c2cb6ca995a79fe79b06a28b9c6b3c513`; synthetic prediction completed. It remains synthetic and unapproved.
- Existing isolated local MLflow evidence is documented in the Chapter 51 implementation record: run `930c7a0244764721aec1ecb3c0b8403e`, 40 metrics, aggregate/report/manifest/model artifacts retrieved and checksum-verified. No Registry registration or production alias. The shared store and remote DagsHub were not accessed in this validation.

### Synthetic incident RAG

The prior isolated demo at `D:\\acss\\tmp\\acss-ch51-rag-synthetic-20261217-a9b4d2` used synthetic lane-scoped runbooks with local E5/Qdrant and retrieved the expected evidence. This proves retrieval for that synthetic demonstration only; it does not validate generation, an enterprise corpus, PostgreSQL persistence, or production authorization.

## Worker transaction hardening

`process_pending_events` now supports `commit=False`. The worker processes events and writes its success heartbeat within the same transaction, then commits once. If that heartbeat update fails, the cycle rolls back before a separate session records a fixed, sanitized `CYCLE_FAILED` status. A synthetic integration test verifies that event/window changes do not survive the failed cycle while the failure heartbeat is recorded. This is SQLite integration evidence, not PostgreSQL transaction evidence.

The event replay test now explicitly asserts that the alert count remains one after replay and late-event processing.

## Limitations

- Docker Engine access is blocked by Windows named-pipe permissions; Docker runtime, container health, Compose service connectivity, and volume persistence are unvalidated.
- PostgreSQL tests and the real independent worker restart/recovery protocol are blocked. SQLite tests do not substitute for PostgreSQL.
- Scenarios A–E have synthetic generator/aggregate benchmark coverage but no scenario-specific API/worker/alert assertions; they remain `NOT_RUN` in the acceptance matrix.
- Agent identity/authentication is absent; `actor_ref` is not an authenticated identity. Production remains blocked.
- No production model is approved; no synthetic model is registered or promoted.
- The repository-root Ruff command still finds malformed/empty notebook JSON and existing unused imports in notebooks; these notebooks were not edited. The Chapter 51 Python source Ruff scope is clean.
- No changes were made to `.env`, historical MLflow stores, existing Docker volumes, or staged CSV deletions.

## Evidence files

- `docs/operations/chapter51-validation/acceptance_matrix.json`
- `docs/operations/chapter51-validation/validation_record.md`

Neither file was staged. Temporary synthetic outputs and fresh SQLite migration databases remain outside the repository under `D:\\acss\\tmp`.
