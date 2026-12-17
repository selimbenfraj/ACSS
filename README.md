# ACSS — AI-Powered Dual-Lane Customer Support System

ACSS is designed to support internal employees and external customers through a shared ticket workflow, with three AI capabilities: automatic triage, retrieval-augmented response drafting, and ticket-volume anomaly detection. The former `Aziz` project overview described this target architecture; its useful dual-lane and AI-component context is retained here.

## Repository status

This repository contains a classification data and training pipeline, MLflow tracking and registry helpers, and FastAPI classification and development incident endpoints. Development mode can explicitly use a fictitious classifier; MLflow serving requires an exact version authorized by a completed Chapter 35 champion promotion. No non-synthetic production model is currently activated. Chapter 28 and Chapter 33 experiments have evaluation records, but their local artifacts and scores are not business approval or proof of production readiness. The RAG and anomaly components now include development retrieval, event-processing and evaluation paths; Chapter 51 remains synthetic-only and partially complete, with no production-approved anomaly policy, real agent authentication, or validated Docker/PostgreSQL runtime.

## MLflow architecture

```text
Training/evaluation process
        │ MLflow client API
        ▼
MLflow Tracking Server ─── PostgreSQL metadata backend (Docker)
        │                   SQLite metadata backend (local mode)
        └────────────────── Persistent artifact volume
```

The module provides three experiments:

- `acss-auto-triage`
- `acss-rag-drafting`
- `acss-anomaly-detection`

Reusable helpers log parameters, measured metrics, artifacts, and scikit-learn models. Classification helpers calculate metrics from supplied labels; RAG and anomaly metrics require relevance/incident labels or explicit observations. Missing ground truth is not replaced with invented scores.

The Registry helpers support model versions and explicit `candidate` / `champion` aliases. Registration does not assign aliases, and the legacy direct promotion helper fails closed. Chapter 35's controlled promotion API requires a passing Chapter 34 final-test gate and an approval record bound to the exact version and evaluation; synthetic provenance cannot promote `champion`. The repository cannot authenticate the approver or verify an external approval system, and no production champion is configured. See [classification lifecycle](docs/classification_model_lifecycle.md), [Chapter 34 acceptance gate](docs/chapter34_evaluation_acceptance_gate.md), and [Chapter 35 controlled promotion](docs/chapter35_controlled_model_registry_promotion.md).

Evidently support is optional and only creates a report when real reference and current datasets are provided. Threshold checks can request investigation. There is no production drift feed, Grafana dashboard, feedback override-rate calculation, automatic retraining, or deployment monitoring in this repository snapshot.

## Local setup

Use Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-mlops-dev.txt
```

Start the local MLflow server in one terminal. MLflow uses local SQLite metadata and local artifacts by default:

```powershell
mlflow server --host 127.0.0.1 --port 5000
```

In another terminal, point the demo client at that server and run it:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python scripts/train_demo_classifier.py
```

Open the UI at <http://127.0.0.1:5000>. To explicitly register the demo model, choose and supply an approved F1 floor (registration does not promote an alias):

```powershell
python scripts/train_demo_classifier.py --register --minimum-macro-f1 <your-approved-floor>
```

The example uses scikit-learn's bundled Iris dataset and logs a classification report, confusion matrix, measured metrics, parameters, and model. It is separate from ACSS data and the future XLM-RoBERTa model.

## Docker setup

Docker Compose defines the FastAPI backend, MLflow service, and dedicated PostgreSQL database. MLflow metadata, model artifacts, and backend monitoring aggregates use separate named volumes. The Chapter 39 backend image build succeeds; local runtime validation is limited to read-only checks that do not change existing service state.

Compose reads non-secret settings from the process environment and `.env`. The PostgreSQL password comes from the external file-backed Compose secret `../acss-local-secrets/mlflow_db_password`, mounted read-only at `/run/secrets/mlflow_db_password` in both the database and MLflow services. It is not stored in `.env`, interpolated into a database URI, or printed by `docker compose config`. Keep the secret file outside the repository and unchanged; when reusing an existing PostgreSQL volume, its password was fixed at initialization time.

```powershell
Set-Location D:\acss\ACSS
$env:MLFLOW_DB_USER = "mlflow"
$env:MLFLOW_DB_NAME = "mlflow"
# The password is read only from the external Compose secret file; never print it.

# Inspect existing project containers/volumes and rendered Compose resources first.
docker compose ps --all
docker volume ls
docker compose config --services
docker compose config --volumes
docker compose config --quiet

# Build/start only after reviewing the resources above. No volumes are deleted.
docker compose build mlflow
docker compose up -d --wait mlflow-db mlflow
docker compose ps
docker compose logs --tail 100 mlflow-db mlflow
docker compose exec -T mlflow-db pg_isready -U $env:MLFLOW_DB_USER -d $env:MLFLOW_DB_NAME
Invoke-RestMethod http://localhost:5000/health
```

The tracking UI is at <http://localhost:5000>. To stop services while retaining data:

```powershell
docker compose down
```

To intentionally delete MLflow metadata and artifacts, remove the volumes explicitly with `docker compose down -v`.

Client settings for the Compose service:

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python scripts/train_demo_classifier.py
```

For local clients in another container, use the service DNS name `http://mlflow:5000` instead of `localhost`.

The Compose server allows localhost UI/client requests and the `mlflow:5000` service host. The Docker build context excludes local `.env`, model runs, datasets, and virtual environments.

## Tests

### Docker-free tests

```powershell
python -m pip install -r requirements-mlops-dev.txt
python -m pytest tests/unit/test_compose_config.py tests/unit/test_mlops_metrics.py tests/unit/test_mlflow_tracking.py tests/unit/test_xlmr_mlflow_adapter.py -q
```

The model-validation workflow runs targeted classification, PII, MLflow, Registry, trusted-loader, calibration, and API tests. They use synthetic fixtures and isolated temporary stores; some fit small synthetic estimators. They do not require ACSS ticket data, Docker, PostgreSQL, model downloads, or a GPU. MLflow tests use local temporary tracking stores. Passing them does not validate a Docker deployment, remote tracking, or production serving.

### Docker-dependent deployment checks

The following checks require Docker Desktop's Engine to be accessible from the PowerShell process. Compose health, PostgreSQL readiness, and the HTTP health endpoint are deployment checks. For an end-to-end run, set `MLFLOW_TRACKING_URI` to `http://localhost:5000` and run the Iris smoke demo:

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python scripts/train_demo_classifier.py
```

The script prints an MLflow run ID. Confirm its parameters, metrics, artifacts, and model in the MLflow UI at <http://localhost:5000>. Persistence checks require restarting the services without `docker compose down -v`, then retrieving that same run and its artifacts again. Docker deployment checks are not included in the Docker-free pytest command above.

## Classification status and experiment boundaries

### Data and classical models

The repository includes the Chapter 23 split and manifest infrastructure, the Chapter 26 data preparation workflow, and TF-IDF classification code for classical estimators. Chapter 28 evaluated a LinearSVC configuration using validation for model selection and recorded a final test evaluation. Chapter 33 rebuilt that candidate with sigmoid CalibratedClassifierCV, with preprocessing inside the train-only cross-validation folds; it recorded one final test evaluation after freezing the protocol. These are experimental results for the selected dataset, not business quality gates. Exact protocols and metrics are documented in [Chapter 28 tracking recovery](docs/chapter28_tracking_recovery_audit.md) and [Chapter 33](docs/chapter33_calibrated_classifier.md).

Dataset owner approval covers internal academic experimentation only. The Kaggle Version 8 license remains unverified; public redistribution of source data, derived data, and model artifacts is not approved. Keep local datasets, model files, and MLflow stores private.

### XLM-R experiment

Chapter 29 completed five training epochs on Colab and reported validation Macro-F1 0.6549915 and validation accuracy 0.6616667. Its runtime and checkpoints were lost, and final Test metrics are unavailable. The reported validation values must not be interpreted as Test results. No Chapter 29 model is available or approved for serving; see the [execution record](docs/chapter29_execution_record.md).

### Inference API and model lifecycle

POST /api/v1/ai/classify is implemented with an injectable ClassificationService. Development mode uses a clearly marked synthetic dummy with fictitious constant confidence; it is not a trained model. MLflow serving requires an exact version that passes Chapter 35 promotion verification and the trusted loader checks. No non-synthetic model is currently activated. See the [API documentation](docs/chapter30_classification_inference_api.md), [serving architecture](docs/chapter31_model_serving_architecture.md), [Chapter 35 promotion controls](docs/chapter35_controlled_model_registry_promotion.md), and [Chapter 36 serving guide](docs/chapter36_production_model_serving.md).

Chapter 50 adds the local RAG knowledge base, safe document ingestion, versioned lane-scoped chunks, BM25 retrieval, optional local E5/Qdrant dense retrieval, citation-checked draft workflow, agent review, and aggregate RAG monitoring. The current verified path is BM25 over synthetic content. See [Chapter 50 RAG and LLM system](docs/chapter50_rag_llm_system.md) for current runtime evidence and deployment boundaries. Chapter 51 adds a development-only anomaly detection foundation: synthetic statistical/Isolation Forest experiments, bounded ticket-event processing, incident/alert persistence contracts, gated review API and a dashboard page. Backend and frontend regression suites passed; Docker Desktop was reachable only via the approved elevated diagnostic, and an isolated PostgreSQL migration plus a limited two-process worker smoke test succeeded. Scenario-specific A–E and full incident/alert worker-recovery acceptance remain incomplete. Automatic incident grouping remains disabled after weak correlation precision. Authentication, production model approval, and production safeguards remain incomplete. See the [Chapter 51 implementation record](docs/chapter51_anomaly_incident_intelligence.md) and [final validation evidence](docs/operations/chapter51-validation/validation_record.md). The XLM-R adapter is a tracking integration point, not a claim that the lost Chapter 29 model can be reconstructed without training.

Chapter 40 consolidates backend runtime configuration, keeps classification validation errors free of submitted text, documents the OpenAPI error schemas, and allows explicit frontend CORS origins through `ACSS_CORS_ALLOWED_ORIGINS`. Monitoring data remains aggregate-only and its endpoints use `X-ACSS-Monitoring-Key` when configured (mandatory in staging/production). Docker image build succeeds, but local runtime validation is still pending because the existing PostgreSQL password is not available to Compose; no production champion has been confirmed. See [Chapter 40 integration](docs/chapter40_final_integration.md).

## MLOps files

- `mlops/mlflow/` — tracking configuration, logging helpers, scikit-learn/Transformers flavor adapters, and registry lifecycle operations.
- `mlops/evaluation/` — classification, retrieval, and anomaly metric functions.
- `mlops/monitoring/` — optional Evidently report adapter and investigation threshold checks.
- `mlops/Dockerfile` and `docker-compose.yml` — reproducible local tracking service with PostgreSQL and persistent artifacts.
- `mlops/pipelines/xlmr_mlflow_adapter.py` — accepts an existing XLM-R model and measured evaluation results.

## Frontend dashboard

Chapters 41–42 provide a React, TypeScript and Vite dashboard integrated with FastAPI. Chapter 50 adds the knowledge document lifecycle and ticket-scoped RAG draft/review controls. No individual prediction history endpoint exists, so the history route reports that capability as unavailable. Monitoring credentials are entered as a password and held in browser memory for the current session only; they are never written to localStorage or cookies. The browser validates the classification response and marks the development dummy's result and confidence as fictitious.

For a local development run, start the backend in one PowerShell terminal from the repository root:

```powershell
$env:ACSS_ENVIRONMENT = "development"
$env:ACSS_CLASSIFIER_MODE = "development"
$env:ACSS_CORS_ALLOWED_ORIGINS = "http://localhost:5173"
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
Set-Location frontend
npm ci
if (-not (Test-Path .env.local)) { Copy-Item .env.example .env.local }
npm run dev -- --host 127.0.0.1 --port 5173
```

`frontend/.env.example` sets `VITE_API_BASE_URL` to `http://localhost:8000`. Open <http://localhost:5173>; the development classifier returns a deliberately fictitious result and is not production approved. Verify health at <http://localhost:8000/health/live> and <http://localhost:8000/ready>. For a same-origin reverse proxy, set `VITE_API_BASE_URL` to an empty value and configure the proxy to forward `/api` and health routes.

Run `npm run build`, `npm run test`, `npm run lint`, and `npm run test:e2e` from `frontend/`. The E2E runner starts isolated local development servers and uses only synthetic requests. See [Chapter 41 frontend dashboard](docs/chapter41_frontend_dashboard.md) and [Chapter 42 integration and E2E](docs/chapter42_e2e_integration.md) for routes, contracts, startup, test scope, privacy boundaries, and limitations. Local frontend validation does not validate Docker deployment or certify a production model.
- `scripts/train_demo_classifier.py` — isolated scikit-learn smoke example.
- requirements-mlops.txt provides pinned MLOps runtime dependencies; requirements-mlops-dev.txt adds pytest and FastAPI HTTP-test dependencies; requirements-monitoring.txt adds Evidently; requirements-transformers.txt adds optional Transformers dependencies.
