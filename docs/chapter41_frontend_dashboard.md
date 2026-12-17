# Chapter 41 — ACSS Frontend Dashboard

## Overview

The frontend is a responsive React and TypeScript single-page application built with Vite. It is an operations and inference interface for the FastAPI backend; it does not load a model, connect directly to MLflow, or present invented operational data.

## Architecture

```text
React Router pages
  ├── Overview ─────────────┐
  ├── Ticket classification ├── TanStack Query ── typed fetch client ── FastAPI
  ├── Monitoring ──────────┤                         ├── /api/v1/ai/classify
  ├── System health ───────┤                         ├── /api/v1/monitoring/*
  ├── Prediction history ─┤                         ├── /health/live
  └── Settings ────────────┘                         └── /ready
```

The main source areas are:

| Path | Responsibility |
| --- | --- |
| `frontend/src/app/` | Router, query client, monitoring-key session context, error boundary |
| `frontend/src/components/layout/` | Sidebar, mobile navigation, top bar and page frame |
| `frontend/src/components/ui/` | Page headers, cards and status indicators |
| `frontend/src/components/charts/` | Reusable Recharts visualizations |
| `frontend/src/components/feedback/` | Loading, empty and safe error states |
| `frontend/src/features/` | Dashboard, classification, monitoring, history, settings and health pages |
| `frontend/src/services/apiClient.ts` | Typed API operations, timeout, cancellation and centralized errors |
| `frontend/src/types/api.ts` | TypeScript shapes matching backend Pydantic responses |
| `frontend/tests/` | Vitest and React Testing Library coverage with mocked fetch |

## Routes

| Route | Functionality |
| --- | --- |
| `/` | Aggregate request KPIs, prediction timeline, active-model class mix, serving summary |
| `/classification` | Ticket input and `POST /api/v1/ai/classify` response |
| `/predictions` | Honest unavailable state: the backend has no per-prediction history endpoint |
| `/monitoring` | Aggregate requests, model statistics, route latency and error aggregates |
| `/system` | Public liveness/readiness and authenticated monitoring/storage/model health |
| `/settings` | API origin display and ephemeral monitoring-key entry/clear |

## Backend contract integration

Classification posts exactly `{ "text": string }` and consumes `label`, `confidence`, `model_name`, and `model_version`. The input cap is 10,000 characters, matching `MAX_TEXT_CHARS` in `backend/app/services/classification_service.py`. The API’s confidence is shown as an estimate and is explicitly not assumed calibrated. The development dummy is visibly a placeholder in its returned model name; no MLflow internals are displayed.

Monitoring uses the implemented routes: `/api/v1/monitoring/summary`, `/requests`, `/latency`, `/models`, `/predictions`, `/errors`, and `/health`. The frontend only uses fields described by the backend schemas in `backend/app/schemas/monitoring.py`. Counters are process-local where reported as such; stored aggregates are best-effort shared SQLite data. The Overview omits average confidence because the backend does not expose it. It does not show recent ticket activity because the backend does not provide an individual history endpoint.

Liveness (`/health/live`) means the process responds. Readiness (`/ready`) means the configured classifier can accept work; HTTP 503 is rendered as `not ready`. Neither state implies model-quality approval or production champion approval.

## Authentication and privacy

Protected monitoring calls attach `X-ACSS-Monitoring-Key` only when a user enters a key in Settings. The password input is cleared after applying. The value remains in React/API-client memory only and is not persisted to localStorage, sessionStorage, cookies, URL parameters, or logs. Clearing the key removes it from memory. HTTP 401 and 403 states provide a generic access message.

Ticket text stays in the classification page’s component state until cleared or the page is left. The frontend does not store ticket text, send it to analytics, or place it in query keys. The API client omits cookies and does not log request or response bodies. Backend monitoring endpoints return aggregates and the dashboard never renders raw ticket content.

The browser necessarily sends the entered monitoring key to the configured backend origin. Deploy only over HTTPS outside local development, and configure the backend’s existing `ACSS_CORS_ALLOWED_ORIGINS`; this chapter does not loosen backend CORS or auth rules.

## Configuration and local development

Copy `frontend/.env.example` to `frontend/.env.local` and set `VITE_API_BASE_URL` to the API origin. An empty value uses same-origin routing, suitable for a reverse proxy. No production URL or secret is bundled. Vite environment values prefixed with `VITE_` are public build-time configuration and must never contain credentials.

```powershell
cd frontend
npm install
Copy-Item .env.example .env.local
npm run dev
```

Commands for validation:

```powershell
npm run build
npm run test
npm run lint
```

## Testing

Vitest and React Testing Library use a mocked `fetch`; tests do not contact the backend or external services. Coverage includes route rendering/navigation, loading and empty states, classification success/validation/API failure, monitoring authentication, health distinction, mobile navigation, API request/error behavior, and safe error rendering.

## Current limitations

- There is no approved production champion confirmed by the repository context; the frontend does not claim that a production model is active.
- Docker runtime validation remains postponed because MLflow cannot authenticate with the existing PostgreSQL database.
- DagsHub remote tracking is not configured.
- The backend does not expose prediction history, a confidence distribution, or a frontend-specific user authentication flow; corresponding production features are not fabricated here.
- Monitoring endpoints may return 401/403 unless backend policy permits the request or the session key is configured. A key cannot be recovered after a page reload because it is intentionally not persisted.
- Automated build and component tests do not substitute for manual browser/accessibility review or deployed-backend integration validation.
