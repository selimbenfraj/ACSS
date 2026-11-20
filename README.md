# ACSS — AI-Powered Dual-Lane Customer Support System

ACSS is designed to support internal employees and external customers through a shared ticket workflow, with three AI capabilities: automatic triage, retrieval-augmented response drafting, and ticket-volume anomaly detection. The former `Aziz` project overview described this target architecture; its useful dual-lane and AI-component context is retained here.

## Repository status

The current `main` snapshot contains the ACSS directory layout, prepared CSV datasets, and data exploration scripts. Many application, training, Docker, and test files in that snapshot are empty placeholders. This checkout therefore does not yet provide a runnable FastAPI service, a trained ACSS classifier, a RAG pipeline, or anomaly detection. The MLflow module below is executable independently, and its scikit-learn example is explicitly a smoke demonstration rather than an ACSS model.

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

The Model Registry uses immutable versions and mutable `candidate` / `champion` aliases. `Staging`, `Production`, and `Archived` are represented as lifecycle tags. Registration checks threshold requirements against metrics saved on that exact run. Promotion rechecks the validation record attached to that model version; training never assigns `champion` automatically. Rollback verifies the target exists, has a validation record, and is older than the current champion.

Evidently support is optional and only creates a report when real reference and current datasets are provided. Threshold checks can request investigation. There is no production drift feed, Grafana dashboard, feedback override-rate calculation, automatic retraining, or deployment monitoring in this repository snapshot.

## Local setup

Use Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
```

Notebook outputs are stripped before commits after installing the hook once:

```powershell
pre-commit install
```

The hook clears saved outputs and execution counts from staged notebooks under `notebooks/`. MLflow's default local SQLite database and artifacts are stored outside the checkout (`%LOCALAPPDATA%\acss\mlflow` on Windows or `$XDG_DATA_HOME/acss/mlflow` on macOS/Linux). Notebook setup and usage are described in [docs/notebook-mlflow.md](docs/notebook-mlflow.md).

Start the local MLflow server in one terminal. MLflow uses local SQLite metadata and local artifacts by default:

```powershell
mlflow server --host 127.0.0.1 --port 5000
```

In another terminal, point the demo client at that server and run it:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
python scripts/train_demo_classifier.py
```

The data preparation pipeline also logs aggregate row counts and quality reports to the `acss-auto-triage` experiment without logging ticket rows:

```powershell
python scripts/01_data_preparation.py
```

Open the UI at <http://127.0.0.1:5000>. To explicitly register the demo model, choose and supply an approved F1 floor (registration does not promote an alias):

```powershell
python scripts/train_demo_classifier.py --register --minimum-macro-f1 <your-approved-floor>
```

The example uses scikit-learn's bundled Iris dataset and logs a classification report, confusion matrix, measured metrics, parameters, and model. It is separate from ACSS data and the future XLM-RoBERTa model.

## Docker setup

Docker Compose starts only the MLflow service and its dedicated PostgreSQL database because the ACSS application services are not implemented in this snapshot. Both metadata and artifacts use named persistent volumes.

Compose reads non-secret settings from the process environment and `.env`. The PostgreSQL password is provided to Compose as an environment-backed Compose secret and is mounted into the two services as a secret file. It is not interpolated into the backend URI or printed by `docker compose config`. To preserve `.env`, set the password only in the current PowerShell session as shown below. When reusing an existing PostgreSQL volume, enter the password originally used to initialize that volume; a new password will not change the stored database password.

```powershell
Set-Location D:\acss\ACSS
$env:MLFLOW_DB_USER = "mlflow"
$env:MLFLOW_DB_NAME = "mlflow"
$securePassword = Read-Host "Existing MLFLOW_DB_PASSWORD (use the configured value for an existing volume)" -AsSecureString
$env:MLFLOW_DB_PASSWORD = [Net.NetworkCredential]::new("", $securePassword).Password
Remove-Variable securePassword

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

These tests need no Docker, PostgreSQL, model downloads, or GPU. The Compose configuration and SQLAlchemy URL encoding checks are static/unit tests. The MLflow client integration tests use a temporary SQLite backend and local artifacts; they cover tracking, model loading, registration, validation, aliases, and rollback. The XLM-R adapter test mocks the Transformers flavor. Passing this suite does not validate the Compose services.

### Docker-dependent deployment checks

The following checks require Docker Desktop's Engine to be accessible from the PowerShell process. Compose health, PostgreSQL readiness, and the HTTP health endpoint are deployment checks. For an end-to-end run, set `MLFLOW_TRACKING_URI` to `http://localhost:5000` and run the Iris smoke demo:

```powershell
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
python scripts/train_demo_classifier.py
```

The script prints an MLflow run ID. Confirm its parameters, metrics, artifacts, and model in the MLflow UI at <http://localhost:5000>. Persistence checks require restarting the services without `docker compose down -v`, then retrieving that same run and its artifacts again. Docker deployment checks are not included in the Docker-free pytest command above.

## Connecting the ACSS models later

### What is present in this checkout

`scripts/01_data_preparation.py` reads raw CSVs under `data/raw/`, cleans text, anonymizes customer tickets, combines fields into `ticket_text`, and prepares category/routing/priority labels. The notebook `04_train_test_split.ipynb` creates stratified train/validation/test CSVs, including `data/splits/multilingual_type/{train,validation,test}.csv`. The prepared splits retain string labels. No XLM-R model, tokenizer training call, label encoder, evaluation pipeline, model save step, or FastAPI inference handler is implemented: the corresponding classification and API files are empty placeholders.

The adapter accepts an already-trained Hugging Face model/pipeline and the real metrics/reports produced by a future classifier. It does not load datasets, tokenize tickets, train a model, infer labels, or log ticket examples.

Install the optional Transformers dependency set and a PyTorch build compatible with the host (choose CPU/CUDA from the official PyTorch installer):

```powershell
python -m pip install -r requirements-transformers.txt
```

After the collaborator's training/evaluation code has produced the values below, call the adapter. `trained_model` may be a Transformers pipeline or a component mapping containing its model and tokenizer.

```python
from mlops.pipelines.xlmr_mlflow_adapter import (
    XLMRTrainingMetadata,
    log_xlmr_training_result,
)

metadata = XLMRTrainingMetadata(
    model_identifier="FacebookAI/xlm-roberta-base",
    dataset_version="multilingual_type_split_v1",
    learning_rate=learning_rate,
    batch_size=batch_size,
    epochs=epochs,
    max_sequence_length=max_sequence_length,
    optimizer=optimizer_name,
    training_configuration=training_config,
    evaluation_configuration=evaluation_config,
    label_mapping=label_mapping,
)

logged = log_xlmr_training_result(
    trained_model={"model": model, "tokenizer": tokenizer},
    metadata=metadata,
    evaluation_metrics=validation_metrics,  # already computed by the ACSS pipeline
    classification_report=validation_report,
    confusion_matrix=validation_confusion_matrix,
    training_duration_seconds=measured_training_seconds,
)
```

The adapter logs accuracy, macro precision/recall/F1, weighted F1, and measured training duration, plus the classification report, confusion matrix, evaluation/training configuration, label mapping, and model. It stores only aggregate evaluation artifacts and metadata. To request registration, pass both `registered_model_name` and approved `registration_minimums`; validation is checked against that run's recorded metrics. Registration does not move aliases.

Promotion and rollback remain explicit operations:

```python
from mlops.mlflow.registry import promote_model, rollback_champion

# Supply gates approved for ACSS; this selects the candidate alias only.
promote_model(model_name, registered_version, minimums=approved_metric_floors, alias="candidate")

# Call only after the separate production approval step.
promote_model(model_name, registered_version, minimums=approved_metric_floors, alias="champion")
rollback_champion(model_name, prior_version, reason="approved rollback reason")
```

1. Connect the actual XLM-RoBERTa training code to the adapter after model training and validation; no training logic is replaced here.
2. Confirm the collaborator's label mapping and dataset version against the checked-in splits. Do not log ticket text or raw rows.
3. Register only after evaluation passes explicit thresholds, then assign `candidate` or `champion` through the approval workflow.
4. Add RAG retrieval labels and citation/groundedness judgments before enabling those evaluations.
5. Add labeled incident data before reporting anomaly precision/recall/F1. Connect application feedback before calculating an agent override rate.
6. Integrate the API, deployment metrics, Grafana dashboards, and retraining workflow after their application services exist.

## MLOps files

- `mlops/mlflow/` — tracking configuration, logging helpers, scikit-learn/Transformers flavor adapters, and registry lifecycle operations.
- `mlops/evaluation/` — classification, retrieval, and anomaly metric functions.
- `mlops/monitoring/` — optional Evidently report adapter and investigation threshold checks.
- `mlops/Dockerfile` and `docker-compose.yml` — reproducible local tracking service with PostgreSQL and persistent artifacts.
- `mlops/pipelines/xlmr_mlflow_adapter.py` — accepts an existing XLM-R model and measured evaluation results.
- `scripts/train_demo_classifier.py` — isolated scikit-learn smoke example.
- `requirements-mlops.txt` — pinned runtime dependencies; `requirements-mlops-dev.txt` adds pytest; `requirements-monitoring.txt` adds Evidently; `requirements-transformers.txt` adds the optional compatible Transformers package.
