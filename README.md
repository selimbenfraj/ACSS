# AI Support Intelligence Platform

> AI-assisted customer support for **internal employees** and **external customers**, combining automatic ticket triage, retrieval-augmented response drafting, anomaly detection, human review, and MLOps foundations.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/UI-React-61DAFB?logo=react&logoColor=111)](https://react.dev/)
[![PostgreSQL](https://img.shields.io/badge/DB-PostgreSQL-4169E1?logo=postgresql&logoColor=white)](https://www.postgresql.org/)
[![Docker](https://img.shields.io/badge/Runtime-Docker-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)

## 1. Project overview

The platform implements a dual-lane support workflow:

```text
                    ┌───────────────────────────┐
                    │ Internal / External Ticket │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │ Ticket preprocessing      │
                    └─────────────┬─────────────┘
                                  │
              ┌───────────────────┼───────────────────┐
              ▼                   ▼                   ▼
       ┌─────────────┐     ┌─────────────┐     ┌──────────────┐
       │ Auto-triage │     │ RAG retrieval│     │ Anomaly      │
       │             │     │ + draft      │     │ detection    │
       └──────┬──────┘     └──────┬──────┘     └──────┬───────┘
              └───────────────────┼───────────────────┘
                                  ▼
                    ┌───────────────────────────┐
                    │ Agent review / editing    │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │ Feedback + evaluation     │
                    └─────────────┬─────────────┘
                                  │
                                  ▼
                    ┌───────────────────────────┐
                    │ MLOps / monitoring        │
                    └───────────────────────────┘
```

The repository is intentionally a **runnable engineering baseline**. It is suitable for an academic project, prototype, or foundation for a production implementation. Production deployment still requires authentication, authorization, secret management, stronger privacy controls, durable event processing, model governance, and security hardening.

## 2. Current capabilities

### Support workflow
- Internal employee and external customer lanes.
- Ticket creation and persistence in PostgreSQL.
- Ticket listing and detail retrieval.
- Human feedback actions: approve, edit, reject.

### Automatic triage
The baseline classifier predicts:
- category
- priority
- routing team
- sentiment
- confidence scores

A deterministic keyword fallback keeps the application usable before a trained model is generated.

### RAG response drafting
- Local knowledge base under `data/knowledge/`.
- Sentence-transformer embeddings when the dependency is available.
- Similarity-based retrieval.
- Grounded response drafting from retrieved knowledge.
- Source names and similarity scores are returned with ticket creation.

> Current ingestion supports `.txt` and `.md` files. PDF/DOCX ingestion is a planned extension, not a current capability.

### Anomaly detection
- Rolling ticket-stream baseline in the API service.
- Separate `IsolationForest` implementation under `ml/anomaly/` for model experimentation.

### MLOps foundation
- MLflow tracking in the training pipeline.
- Classification F1 logging.
- Model artifact persistence with Joblib.
- GitHub Actions CI for Python compilation/tests and frontend build.

## 3. Technology stack

| Layer | Technology |
|---|---|
| Frontend | React 18 + TypeScript + Vite |
| Backend | FastAPI + Uvicorn |
| Database | PostgreSQL 16 + SQLAlchemy |
| Classical ML | scikit-learn + TF-IDF + Logistic Regression |
| Embeddings | Sentence Transformers |
| Retrieval | NumPy cosine-style similarity |
| Anomaly experiments | Isolation Forest |
| Experiment tracking | MLflow |
| Packaging/runtime | Docker Compose |
| CI | GitHub Actions |
| Testing | pytest |

## 4. Repository structure

```text
ai-support-intelligence/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   ├── pull_request_template.md
│   └── workflows/
│       └── ci.yml
├── backend/
│   ├── app/
│   │   ├── services/
│   │   │   ├── anomaly.py
│   │   │   ├── classifier.py
│   │   │   ├── rag.py
│   │   │   └── ticket_service.py
│   │   ├── db.py
│   │   ├── main.py
│   │   ├── models.py
│   │   └── schemas.py
│   ├── Dockerfile
│   └── requirements.txt
├── data/
│   ├── knowledge/
│   └── train/
├── docs/
│   ├── api.md
│   ├── architecture.md
│   ├── deployment.md
│   ├── development.md
│   └── evaluation.md
├── frontend/
│   ├── src/
│   ├── Dockerfile
│   ├── package.json
│   └── vite.config.ts
├── infra/
│   └── init.sql
├── ml/
│   ├── anomaly/
│   ├── classification/
│   └── rag/
├── tests/
├── .env.example
├── .gitignore
├── docker-compose.yml
├── LICENSE
├── Makefile
└── README.md
```

## 5. Quick start with Docker

### Prerequisites

Install:

- Docker Desktop
- Git
- VS Code (recommended)

### Start the platform

```bash
git clone https://github.com/selimbenfraj/ACSS.git
cd ai-support-intelligence
cp .env.example .env
docker compose up --build
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
docker compose up --build
```

### Services

| Service | URL |
|---|---|
| Frontend | http://localhost:5173 |
| FastAPI | http://localhost:8000 |
| Swagger UI | http://localhost:8000/docs |
| ReDoc | http://localhost:8000/redoc |
| MLflow | http://localhost:5000 |
| PostgreSQL | localhost:5432 |

Stop the stack with:

```bash
docker compose down
```

Remove persistent Docker volumes only when you intentionally want to reset local data:

```bash
docker compose down -v
```

## 6. Local ML development

Create a Python environment:

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt
```

Train the baseline multi-task classifier:

```bash
python ml/classification/train.py
```

The resulting artifact is written to:

```text
artifacts/classifier/model.joblib
```

Artifacts are intentionally ignored by Git.

## 7. Knowledge-base ingestion

Add `.txt` or `.md` files to:

```text
data/knowledge/
```

Then run:

```bash
python ml/rag/ingest.py
```

The generated retrieval artifacts are written under:

```text
artifacts/rag/
```

The current API also loads the local knowledge directory directly when it starts, so ingestion is primarily useful for producing reusable embedding artifacts and experimenting with the retrieval pipeline.

## 8. Example API request

Create an external customer ticket:

```bash
curl -X POST http://localhost:8000/api/tickets \
  -H "Content-Type: application/json" \
  -d '{
    "lane": "external",
    "customer_id": "C-100",
    "text": "My VPN keeps disconnecting and I cannot access the portal."
  }'
```

Windows PowerShell:

```powershell
$body = @{
  lane = "external"
  customer_id = "C-100"
  text = "My VPN keeps disconnecting and I cannot access the portal."
} | ConvertTo-Json

Invoke-RestMethod `
  -Uri http://localhost:8000/api/tickets `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

See [`docs/api.md`](docs/api.md) for all current endpoints.

## 9. Configuration

Copy `.env.example` to `.env` and adjust values as required.

| Variable | Purpose | Default |
|---|---|---|
| `DATABASE_URL` | SQLAlchemy PostgreSQL connection | local Docker PostgreSQL |
| `MLFLOW_TRACKING_URI` | MLflow tracking server | `http://mlflow:5000` |
| `API_PORT` | API port | `8000` |
| `FRONTEND_ORIGIN` | Frontend origin | `http://localhost:5173` |
| `EMBEDDING_MODEL` | Sentence-transformer model name | `sentence-transformers/all-MiniLM-L6-v2` |
| `LLM_PROVIDER` | LLM integration selector | `mock` |
| `LLM_MODEL` | Optional provider model name | empty |

The current implementation uses a provider-independent grounded fallback rather than a live external LLM API. `LLM_PROVIDER` and `LLM_MODEL` are configuration placeholders for future provider integration.

## 10. Testing and quality checks

Run Python compilation:

```bash
python -m compileall backend ml tests
```

Run tests:

```bash
pytest -q
```

Build the frontend:

```bash
cd frontend
npm install
npm run build
```

Or use the Makefile:

```bash
make check
```

CI runs these core checks automatically on pushes and pull requests.

## 11. API surface

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Service health |
| `POST` | `/api/tickets` | Create and analyze a ticket |
| `GET` | `/api/tickets` | List recent tickets |
| `GET` | `/api/tickets/{ticket_id}` | Retrieve a ticket |
| `POST` | `/api/tickets/{ticket_id}/feedback` | Record human feedback |
| `GET` | `/api/anomalies` | Current anomaly summary |
| `GET` | `/api/metrics` | Basic platform metrics |

Interactive API documentation is available at `/docs` when the API is running.

## 12. Data model

The PostgreSQL schema currently contains:

- `tickets` — support requests, predictions, confidence scores, and generated drafts.
- `feedback` — human approval/edit/rejection actions and final values.
- `events` — event values reserved for support-stream analytics and anomaly workflows.

See [`infra/init.sql`](infra/init.sql) for the database schema.

## 13. ML workflow

The baseline classification pipeline is:

```text
CSV dataset
   ↓
Train/validation split
   ↓
TF-IDF features
   ↓
Logistic Regression
   ↓
Category / Priority / Routing / Sentiment
   ↓
Weighted F1
   ↓
MLflow
   ↓
Joblib artifact
```

The long-term target architecture can replace the baseline with transformer-based multilingual models while retaining the same evaluation and feedback concepts.

## 14. RAG workflow

```text
Knowledge files
      ↓
Text loading
      ↓
Chunking / normalization
      ↓
Sentence-transformer embeddings
      ↓
Similarity retrieval
      ↓
Top-k evidence
      ↓
Grounded draft
      ↓
Source references
      ↓
Human review
```

Current retrieval is deliberately simple. A production version should introduce durable vector storage, metadata filtering, a reranker, document versioning, and a stronger grounded-generation layer.

## 15. Anomaly workflow

The API baseline maintains a rolling window of ticket observations and flags large increases against the recent baseline.

The separate ML module provides an `IsolationForest` implementation for experimentation:

```text
Ticket/event stream
       ↓
Aggregation
       ↓
Baseline / feature creation
       ↓
Isolation Forest
       ↓
Anomaly score
       ↓
Incident candidate
```

A production implementation should persist the stream, aggregate by time/category/team, and combine statistical and semantic signals.

## 16. Human-in-the-loop

The agent remains the final decision-maker.

```text
AI recommendation
      ↓
Agent review
 ┌────┼─────┐
 ▼    ▼     ▼
Approve Edit Reject
      ↓
   Feedback
      ↓
Evaluation / retraining signal
```

This design is important for support environments where incorrect routing or unsupported answers can directly affect users.

## 17. Evaluation roadmap

Recommended evaluation metrics include:

### Classification
- Accuracy where appropriate.
- Precision / recall / F1.
- Confusion matrices.
- Confidence calibration.
- Human override rate.

### RAG
- Recall@K.
- MRR.
- nDCG.
- Retrieval relevance.
- Groundedness.
- Citation accuracy.
- Response acceptance/edit rate.

### Anomaly detection
- Precision/recall on labeled incidents when labels exist.
- False-positive rate.
- Detection latency.
- Incident correlation quality.

See [`docs/evaluation.md`](docs/evaluation.md).

## 18. Production hardening checklist

This repository is not a production-ready security boundary. Before production use, implement at minimum:

- [ ] Authentication and authorization.
- [ ] Role-based agent permissions.
- [ ] Secrets management.
- [ ] PII detection, masking, retention, and deletion policies.
- [ ] Audit logging.
- [ ] Rate limiting.
- [ ] Durable asynchronous queues.
- [ ] Production vector database.
- [ ] Real LLM provider with guardrails.
- [ ] Prompt/version management.
- [ ] Model registry and approval gates.
- [ ] Monitoring and alerting.
- [ ] Data/model drift detection.
- [ ] Automated retraining with approval gates.
- [ ] Load and resilience testing.
- [ ] Database migrations.
- [ ] Backup and disaster recovery.

See [`docs/deployment.md`](docs/deployment.md).

## 19. Development workflow

Recommended Git workflow:

```text
main
 │
 ├── feature/backend-ticket-api
 ├── feature/ml-classifier
 ├── feature/rag-retrieval
 ├── feature/frontend-dashboard
 └── feature/mlops-monitoring
```

Use small pull requests with tests and documentation updates. The CI workflow should pass before merging.

See [`docs/development.md`](docs/development.md).

## 20. Project roadmap

The repository aligns with the broader implementation plan:

| Phase | Focus |
|---|---|
| 0 | Platform foundation |
| 1 | Ticket management |
| 2 | Data engineering |
| 3–4 | Baseline and transformer auto-triage |
| 5–7 | Knowledge base, RAG, and LLM generation |
| 8–9 | Anomaly and incident intelligence |
| 10 | Human-in-the-loop dashboard |
| 11 | Evaluation and feedback |
| 12–13 | MLOps and observability |
| 14 | Final integration and production-readiness validation |

## 21. Jira integration

The repository can be managed through the accompanying Jira bootstrapper used to create the project, board, epics, sprints, and `SUP-*` implementation issues.

The recommended Jira structure is:

```text
AISUP
├── Scrum Board
├── 15 Epics
├── 15 Sprints
└── SUP-1 ... SUP-135
```

The Jira bootstrapper is maintained separately from the application repository so deployment and project-management tooling remain decoupled.

## 22. Contributing

1. Create a feature branch.
2. Implement the change.
3. Add or update tests.
4. Update documentation if behavior changes.
5. Run `make check` or the equivalent commands.
6. Open a pull request.

See [`CONTRIBUTING.md`](CONTRIBUTING.md).

## 23. License

This project is released under the MIT License. See [`LICENSE`](LICENSE).

## 24. Disclaimer

This repository is an engineering/academic prototype. AI-generated classifications and response drafts must be reviewed before use in real customer-support workflows. Do not place production secrets, credentials, or sensitive customer data in this repository.
