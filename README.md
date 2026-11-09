# ACSS — AI-Powered Dual-Lane Customer Support System

ACSS is a React + FastAPI support platform for internal employees and external customers. It combines multilingual ticket triage, grounded knowledge-assisted drafting, human approval, incident signals, CSAT, SLA tracking, operational analytics, and optional MLflow lifecycle tooling.

## Current implementation

The current project includes:

- React/Vite frontend and FastAPI/SQLAlchemy backend with PostgreSQL deployment via Docker Compose.
- Internal and External ticket lanes, audit history, customer ownership isolation, and optional role-based authentication.
- Three reproducible multilingual TF-IDF + Logistic Regression classifiers (priority, queue, type), with explicit rule-based fallback and model provenance.
- Source-cited knowledge retrieval: TF-IDF sparse search by default, plus optional Sentence Transformers dense embeddings persisted and searched in Qdrant.
- Extractive grounded draft responses by default; optional OpenAI-compatible LLM generation with citation checks and mandatory human review.
- Explicitly approved SMTP email delivery and Slack/Teams-compatible team webhook posts, with persistent delivery logs.
- One-time CSAT surveys, configurable priority-based first-response and resolution SLA targets, first-response/resolution timestamps, and live operational analytics.
- Persistent workspace settings, statistical incident signals, prediction-label drift indicators, and explicit MLflow registration/promotion workflows.

## Important limitations

The classifier is an initial baseline with modest held-out macro-F1 (priority 0.514, queue 0.433, type 0.585) and is not validated for autonomous decisions. Model scores are not calibrated probabilities. Dense embeddings require the optional dependency and first-run model download; otherwise retrieval falls back to sparse TF-IDF. Qdrant provides persistent cosine vector search; dense embeddings require the optional model download. The configured chat webhook posts to an internal team channel, not a customer chat session. First-response time is measured from successful SMTP delivery only. Prediction PSI monitors predicted-label distributions, not text drift or model accuracy. MLflow promotion does not automatically deploy new artifacts to live inference.

See [`README_CONTINUATION.md`](README_CONTINUATION.md) for setup, configuration, API usage, testing, and production-hardening requirements. See [`docs/api.md`](docs/api.md) for endpoints and [`FINAL_COMPLETION_REPORT.md`](FINAL_COMPLETION_REPORT.md) for the latest verification record.
