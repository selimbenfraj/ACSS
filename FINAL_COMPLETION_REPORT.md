# ACSS — final engineering and deployment verification report

## Implemented platform capabilities

- React/Vite frontend and FastAPI backend with PostgreSQL persistence and separate Internal/External ticket lanes.
- Multilingual ticket classification, grounded knowledge retrieval, source citations, human-reviewed response drafts, and optional dense multilingual embeddings persisted in Qdrant.
- MLflow experiment tracking, registry listing, metric-gated registration, explicit candidate/champion aliases, and prediction-label drift monitoring.
- Approved outbound email and internal team-channel webhook delivery with durable notification logs.
- One-time CSAT surveys, priority-based first-response and resolution SLAs, persisted workspace settings, and operational analytics.

## CI and automated verification changes

- GitHub Actions now has separate backend-test, frontend-production-build, and full Docker Compose smoke-test jobs.
- The backend CI job installs the pinned MLflow dependency and explicitly imports it before running the complete test suite, so MLflow tests cannot silently skip because that dependency is missing.
- The Compose smoke job validates Compose configuration, builds all six services, waits for health checks, checks API/frontend/MLflow/Qdrant endpoints, and verifies anonymous ticket access is rejected when authentication is enabled.
- CI uses isolated dummy credentials only; it does not use real provider credentials.
- Added deployment configuration checks and provider smoke-test scripts.

## Deployment hardening

- Docker Compose enables authentication by default and requires real, non-placeholder deployment values for database passwords, JWT signing secret, bootstrap administrator credentials, public URL, and CORS origins.
- App DB password, MLflow DB password, JWT secret, bootstrap administrator password, LLM API key, Qdrant API key, SMTP password, and chat webhook URL are mounted as environment-backed Compose secrets. The backend entrypoint loads them from secret files; database credentials are not embedded in the Compose service environment.
- Backend container runs as a non-root user, with a read-only root filesystem, a writable temporary filesystem, named persistent data volumes, and `no-new-privileges`.
- Backend, frontend, MLflow, and Qdrant host ports bind to loopback. Remote access requires a separately configured TLS reverse proxy.
- Nginx adds browser security headers and rate limits login/bootstrap requests. The frontend stores access tokens in session storage and fails closed if authentication configuration cannot be fetched.
- SMTP requires TLS (implicit TLS on 465 or STARTTLS on other ports); chat webhooks must use HTTPS.

## Local checks completed in this workspace

- `PYTHONPATH=backend:. python -m pytest -q -rs` — **40 passed, 3 skipped**.
- The three skipped tests are MLflow integration tests because MLflow could not be installed in this isolated workspace: outbound package access failed due DNS/network unavailability. The CI workflow installs MLflow 3.17.2 and explicitly checks its import before tests.
- `python -m compileall -q backend/app backend/docker_entrypoint.py ai_engine mlops scripts` — passed.
- `docker-compose.yml`, `.github/workflows/ci.yml`, and `.github/workflows/model_validation.yml` — parsed successfully as YAML.
- Deployment preflight passed with isolated CI-only dummy secrets; no secret values were printed.
- Provider smoke-test script executed; SMTP, LLM, Qdrant, and chat were all correctly reported as SKIP because no real provider credentials/services are configured in this environment.
- Dockerfile/context checks confirm the backend entrypoint is included in `.dockerignore` exceptions and the Compose file describes six services.
- TypeScript/TSX syntax transpilation checks passed in the prior build pass. A full Vite build/typecheck could not run because npm dependencies could not be downloaded in this environment.

## Checks that remain unverified here

This environment has no Docker executable and no outbound package network. Consequently, I have **not** claimed that GitHub Actions has passed, that Docker images have built, or that the Compose stack has started. The updated workflow performs these checks on GitHub Actions; its green run must be confirmed after pushing the project.

No real SMTP, chat webhook, LLM, or external Qdrant credentials were supplied, so their authentication was not verified. After configuring your own `.env`, run `python scripts/deployment_preflight.py` and `python scripts/provider_smoke_test.py`. The provider script checks SMTP TLS/login without sending mail, validates an enabled OpenAI-compatible provider using `/models`, and checks Qdrant health/authentication. Chat webhook credentials are only actively tested with the explicit `--send-chat-test` option, which sends a message to the configured channel.

## Before exposing the service publicly

1. Replace every `.env.example` placeholder and keep `.env` out of source control.
2. Run deployment preflight, start Compose, and complete the one-time administrator bootstrap. Rotate the bootstrap password afterward and recreate the backend.
3. Configure a TLS reverse proxy in front of the loopback-bound frontend; do not publish backend, database, Qdrant, or MLflow ports directly to the internet.
4. Run the provider smoke tests with your real credentials and review delivery logs.
5. Confirm the GitHub Actions run is green; complete backups/restore tests, MFA/SSO planning, broader API rate limiting, privacy review, and a deployment-specific security assessment.
