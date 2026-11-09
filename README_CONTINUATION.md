# ACSS — Development and deployment guide

ACSS is a dual-lane support platform for internal employees and external customers. It combines a React/Vite frontend, FastAPI backend, SQLAlchemy persistence, multilingual ticket classification, grounded knowledge retrieval, human review, operations analytics, and optional MLOps integrations.

## Implemented capabilities

- **Tickets:** create/list/update tickets, separate Internal and External lanes, status/assignee/team/priority updates, customer ownership isolation, and immutable audit events.
- **Authentication:** PBKDF2-SHA256 password hashes, signed bearer tokens held in browser session storage, one-time administrator bootstrap, role checks, user creation/deactivation, and customer ticket isolation. Authentication is mandatory in the Docker Compose deployment. The API container runs as a non-root user, uses a read-only root filesystem, and reads the application database password from a mounted secret.
- **Classification:** three reproducible multilingual TF-IDF + Logistic Regression models for priority, queue, and type. Every ticket records model provenance. If artifacts are missing, a transparent rule-based fallback is used. Scores are not calibrated probabilities; sentiment remains rule-based.
- **Knowledge and RAG:** chunking, source IDs, citations, and source-grounded response drafts. TF-IDF sparse retrieval is always available. An optional Sentence Transformers model creates dense multilingual embeddings that are stored persistently in Qdrant (`qdrant_data` volume); SQL `knowledge_chunks` stores source metadata and an embedding cache. Qdrant performs cosine vector search. The default Docker Compose stack includes Qdrant; install the optional Sentence Transformers dependency and set `EMBEDDING_ENABLED=true` to use dense retrieval. Reindex with `POST /api/v1/knowledge/reindex`. If the model or Qdrant service is unavailable, the API explicitly falls back to TF-IDF sparse retrieval.
- **Draft generation:** an extractive cited fallback works offline. An OpenAI-compatible LLM may be configured via environment variables; the system sends the ticket text and retrieved passages, validates citation markers, and falls back if generation is unavailable or citations are invalid. Drafts always require human approval.
- **Outbound delivery:** approved replies can be sent through SMTP email or posted to a configured Slack/Teams-compatible incoming webhook. The webhook is a workspace/team channel, not a customer chat session. No reply is sent before explicit human approval. Delivery attempts are recorded in `notification_logs`.
- **CSAT:** tickets receive a random survey token. After resolution, the customer survey route can submit one rating (1–5) and optional comment. When an approved email is sent for a resolved ticket, the survey URL is included.
- **SLA and analytics:** new tickets receive a due timestamp from priority-based SLA hours. Workspace admins can override the hours. First-response time is recorded on successful SMTP delivery; resolution time is recorded when a ticket is marked Resolved. Analytics show average response/resolution time, completed-ticket SLA compliance, open overdue tickets, reopen counts, and CSAT.
- **Workspace settings:** workspace name, language, timezone, SLA hours, and notification channel enablement are stored in the application database. Credentials remain environment-only.
- **Incidents and drift:** statistical ticket-volume/critical-queue signals plus database-backed prediction-label PSI (24h vs prior 7d). These are monitoring indicators, not proof of model quality degradation or a trained anomaly model.
- **MLflow:** training can log metrics, reports, and scikit-learn model artifacts. Admin-only API and UI workflows can register a logged model after checking metrics and explicitly promote it to `candidate` or `champion`. No automatic promotion or deployment is performed.

## Quick start with Docker Compose

Prerequisites: Docker Desktop / Docker Engine with Compose, and a network connection for image/package downloads.

```bash
cp .env.example .env
```

Edit `.env` before starting Compose. Compose now requires authentication by default and refuses to start if database passwords, a JWT secret, bootstrap administrator credentials, CORS origins, or the public application URL are missing. Use unique `APP_DB_PASSWORD` (at least 24 characters), `MLFLOW_DB_PASSWORD` (at least 24 characters), `JWT_SECRET` (at least 48 random characters), and `BOOTSTRAP_ADMIN_PASSWORD` (at least 14 characters). The deployment preflight rejects placeholders, insecure HTTP public URLs, non-TLS SMTP settings, and non-HTTPS chat webhooks. Optional provider credentials are mounted as Compose secrets rather than placed in the backend service environment. Do not use `AUTH_REQUIRED=false` in a deployed environment.

Database passwords, JWT/bootstrap credentials, and optional LLM, Qdrant, SMTP, and chat-webhook secrets are mounted as environment-backed Compose secrets (not embedded in service environment configuration). Export the `.env` values into the shell that launches Compose:

```bash
# Bash / Linux / macOS
set -a; source .env; set +a
python scripts/deployment_preflight.py
docker compose config --quiet
docker compose up --build -d
```

```powershell
# Windows PowerShell
Get-Content .env | Where-Object { $_ -match '^[A-Za-z_][A-Za-z0-9_]*=' } | ForEach-Object {
  $name, $value = $_ -split '=', 2
  Set-Item -Path "Env:$name" -Value $value
}
python scripts/deployment_preflight.py
docker compose config --quiet
docker compose up --build -d
```

Services:

- Frontend: <http://localhost:5173> (host-loopback binding; place a TLS reverse proxy in front for remote access)
- Backend API: <http://localhost:8000>
- OpenAPI docs: <http://localhost:8000/docs>
- MLflow UI: <http://localhost:5000> (bound to loopback by default)

Named volumes preserve application PostgreSQL, Qdrant vectors, MLflow PostgreSQL, MLflow artifacts, and the optional Hugging Face model cache. `docker compose down` retains volumes. `docker compose down -v` deletes persistent data and should only be used intentionally.

### Bootstrap an administrator

With `AUTH_REQUIRED=true` and the bootstrap email/password configured in `.env`, call once:

```bash
curl -X POST http://localhost:8000/api/v1/auth/bootstrap \
  -H 'Content-Type: application/json' \
  -d '{"email":"admin@example.com","password":"YOUR_BOOTSTRAP_PASSWORD","full_name":"ACSS Administrator"}'
```

Then sign in through the frontend. Bootstrap is one-time and is disabled once any user exists. After the first successful bootstrap, replace `BOOTSTRAP_ADMIN_PASSWORD` in `.env` with a new random value and recreate the backend so the original bootstrap credential is no longer accepted.

### Verify external provider credentials

After exporting `.env` into your shell, run:

```bash
python scripts/provider_smoke_test.py
```

This checks SMTP TLS/login without sending an email, authenticates an enabled OpenAI-compatible provider through its `/models` endpoint, and checks Qdrant health/authentication. A chat incoming webhook cannot be safely authenticated without posting a message; only use `--send-chat-test` when you explicitly want one labeled test message delivered to that team channel. Missing optional providers are reported as `SKIP`, not as verified.

## Local development

Backend:

```bash
cd backend
python -m venv .venv
# activate the environment, then:
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend in another terminal:

```bash
cd frontend
npm install
npm run dev
```

Vite proxies `/api` to `http://localhost:8000`. For local SQL persistence, set `DATABASE_URL=sqlite:///./acss.db`; PostgreSQL is recommended for shared use.

## Dense embeddings (optional)

The default Docker image includes the MLflow client for registry operations. Qdrant runs as a persistent vector database; semantic embeddings are enabled only when the optional dense embedding build flag is enabled. Otherwise retrieval uses sparse TF-IDF. To build with the multilingual Sentence Transformers CPU dependency:

```bash
# .env
INSTALL_DENSE_EMBEDDINGS=true
EMBEDDING_ENABLED=true
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
```

Then rebuild the backend image:

```bash
docker compose build --no-cache backend
docker compose up -d backend
```

The first semantic retrieval downloads the model into the persistent `hf_cache` volume. The model may be large and requires internet access the first time. Dense vectors are persisted in the application's SQL database and re-used until the source chunk or embedding model changes. If the optional package/model cannot load, the service explicitly falls back to TF-IDF; inspect `/api/v1/knowledge/summary` to see the active mode.

For local installation instead:

```bash
pip install -r backend/requirements-embeddings.txt
```

The API container installs the MLflow client by default (`INSTALL_MLFLOW_CLIENT=true`). For local backend development with registry operations, install `backend/requirements-mlops.txt` too.

## Email and team-chat webhook configuration

Set these in `.env` (never commit credentials):

```dotenv
SMTP_HOST=smtp.example.com
SMTP_PORT=587
SMTP_USERNAME=your-smtp-user
SMTP_PASSWORD=your-smtp-password
SMTP_FROM_EMAIL=support@example.com
SMTP_STARTTLS=true
CHAT_WEBHOOK_URL=https://your-approved-chat-provider-webhook
PUBLIC_APP_URL=https://support.example.com
```

Port 465 uses implicit TLS; other ports use STARTTLS when enabled. Configure the provider's approved webhook URL for Slack/Teams-style channel notifications. Workspace Settings can disable either channel without deleting credentials. A Support Agent/Manager/Admin must approve a draft before using **Send email** or **Post to team chat**. A webhook post goes to the configured internal team channel; it is not a direct customer-chat connector. Delivery status and failures appear in `/api/v1/notifications/recent`.

## SLA, CSAT, and reporting definitions

Default targets: Critical 4h, High 8h, Medium 24h, Low 72h. These are defaults, not contractual service commitments. New tickets snapshot their SLA due time at creation; changing workspace targets applies to new tickets, not existing ones. Compliance is calculated only across resolved tickets with an SLA due timestamp; overdue unresolved tickets are reported separately.

First-response time is based on successful SMTP response delivery. If agents respond through an external channel not integrated here, that timestamp must be captured through a future channel adapter; status changes alone do not count as a first response. Resolution time is `resolved_at - created_at`. CSAT is the arithmetic mean of one-time survey ratings from 1 to 5.

## MLflow training and registry

Train and save local classifiers:

```bash
pip install -r requirements-classification.txt
python scripts/train_ticket_classifier.py --seed 42
```

Log measured runs to the configured MLflow tracking server:

```bash
pip install -r requirements-mlops.txt
export MLFLOW_TRACKING_URI=http://localhost:5000
python scripts/train_ticket_classifier.py --seed 42 --mlflow
```

Each task produces a separate run ID. In the MLOps UI, an Admin can register a run by run ID, model name, and a minimum `test_macro_f1` threshold, then explicitly promote a registered version to `champion`. The registry code validates metrics stored on the exact run/version. It does not automatically swap the model artifacts used by the live inference service. A separate controlled deployment/reload process is still required before a champion is served.

Prediction drift is measured as label-distribution PSI from ticket classification observations (24h current vs previous 7d). It does not compare raw input text, true labels, or model error. Review sample counts and ground truth before retraining.

## API documentation

See [`FINAL_COMPLETION_REPORT.md`](FINAL_COMPLETION_REPORT.md) for the latest test/build verification record. See [`docs/api.md`](docs/api.md) or open `/docs` while the backend is running.

## Tests and verification

```bash
cd backend
PYTHONPATH=. pytest -q
cd ..
python -m compileall -q backend/app ai_engine mlops
```

The project also includes root-level unit/integration tests for data prep, model training, metrics, Compose config, MLflow, and adapters. Install the optional test dependencies first:

```bash
pip install -r requirements-dev.txt -r requirements-mlops-dev.txt
pytest -q
```

Frontend production verification:

```bash
cd frontend
npm install
npm run build
```

Docker runtime verification:

```bash
docker compose config --quiet
docker compose up --build -d --wait
docker compose ps
docker compose logs --tail=100 backend frontend mlflow
```

Do not claim production readiness from unit tests alone. Before a public deployment, configure HTTPS termination at a reverse proxy, consider HttpOnly secure-cookie authentication and MFA/SSO, add broader API rate limiting, move provider API/SMTP/webhook credentials to a managed secret store for production, establish backups/restore drills and audit retention, complete privacy review, and run load/security testing.
