# ACSS API

Base path: `/api/v1`; interactive documentation: `/docs`. When `AUTH_REQUIRED=true`, routes require a bearer token except health, auth configuration/bootstrap/login, and public survey submission. Role restrictions are enforced server-side.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | API health |
| GET | `/auth/config` | Public auth configuration |
| POST | `/auth/bootstrap` | One-time administrator bootstrap |
| POST | `/auth/login` | Email/password login |
| GET | `/auth/me` | Current user |
| GET/POST | `/auth/users` | Admin-only user listing/creation |
| PATCH | `/auth/users/{id}` | Admin-only role/active-state update |
| GET/POST | `/tickets` | List/create tickets; customer isolation enforced |
| GET | `/tickets/{reference}` | Ticket details |
| PATCH | `/tickets/{reference}` | Update status, assignee, team, priority; stamps resolution time and audit event |
| GET | `/tickets/{reference}/events` | Audit timeline |
| POST | `/tickets/{reference}/feedback` | Approve/edit/reject draft |
| POST | `/tickets/{reference}/send-response?channel=email` | Send approved draft through configured SMTP |
| POST | `/tickets/{reference}/send-response?channel=chat` | Post approved draft to configured team-chat webhook |
| GET | `/notifications/recent` | Recent notification attempts and delivery outcomes |
| POST | `/ai/classify` | Priority/queue/type inference and provenance |
| GET | `/knowledge` | Knowledge document list |
| GET | `/knowledge/summary` | Corpus size and active retrieval mode |
| POST | `/knowledge/search` | Source-cited chunk retrieval |
| POST | `/knowledge/upload` | Upload UTF-8 Markdown/text (1 MB maximum) |
| POST | `/knowledge/reindex` | Persist dense embeddings when optional model is installed |
| POST | `/surveys/{token}` | Public one-time customer satisfaction survey (1–5) |
| GET | `/analytics/summary` | Ticket/event distributions |
| GET | `/analytics/operational` | CSAT, SLA compliance/breaches, first response, resolution, reopen metrics |
| GET | `/incidents/anomalies` | Statistical ticket-volume and critical queue signals |
| GET | `/mlops/status` | MLflow health and classifier artifact status |
| GET | `/mlops/drift` | Prediction-label PSI (24h vs preceding 7d) |
| GET | `/mlops/registry` | Registered models and versions; Admin/Manager |
| POST | `/mlops/register` | Register a validated logged run; Admin only |
| POST | `/mlops/promote` | Revalidate and assign `candidate`/`champion`; Admin only |
| GET/PUT | `/workspace/settings` | Read/update persisted workspace/SLA/notification settings |
| GET | `/feedback/summary` | Feedback action counts |
| GET | `/activity/recent` | Recent ticket events |

## Delivery behavior

A draft must have feedback state `Approved` before the send endpoint accepts it. SMTP credentials are environment-only (`SMTP_HOST`, `SMTP_PORT`, `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_FROM_EMAIL`, `SMTP_STARTTLS`). The chat channel is an incoming webhook for a workspace channel, configured with `CHAT_WEBHOOK_URL`; it is not a customer messaging session. Every attempt is stored in `notification_logs`. Email delivery is synchronous and depends on the configured SMTP provider accepting the message.

## CSAT and SLA

Every new ticket gets a random survey token and an SLA due timestamp. Default resolution targets are Critical 4h, High 8h, Medium 24h, Low 72h; first-response targets are 1h, 4h, 8h, and 24h respectively. Admins can persist separate overrides. Target changes apply to new tickets only. Survey submission is public but token-protected and single-use; it is allowed only after ticket resolution. First response is timestamped on successful SMTP send, not merely when status changes. Resolution is timestamped when status changes to Resolved.

## Retrieval

Sparse TF-IDF cosine retrieval is always available. If `sentence-transformers` is installed and `EMBEDDING_ENABLED=true`, multilingual dense embeddings are persisted in Qdrant (named volume `qdrant_data`) and searched using cosine similarity. SQL `knowledge_chunks` stores source metadata and cached vectors. Check `/knowledge/summary` for active mode; if the model or Qdrant is unavailable, retrieval falls back to sparse TF-IDF.

## MLOps

Training logs measured test/validation metrics and model artifacts with `python scripts/train_ticket_classifier.py --mlflow`. Admin registration requires a run ID and minimum metric thresholds. Promotion rechecks metrics stored on the exact model version. Promotion changes the registry alias only; it does not hot-swap or deploy model files to the API inference path. Drift PSI is computed from observed predicted labels, not raw text or ground-truth performance.
