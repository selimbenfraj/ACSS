# ACSS agent rules

Read `README.md` and the relevant `docs/` chapter before changing architecture or
configuration. Match the existing FastAPI/React/MLflow/Docker Compose layout.

## Preserve work and data

- Preserve all existing staged and unstaged changes, including the 25 staged CSV
  deletions. Never restore, re-add, or edit those files.
- Never commit or push without explicit user approval. Never use `git reset`,
  `git clean`, `git add .`, or history rewriting.
- Never inspect, print, copy, or modify `.env` or any credential, password, token,
  or API key value. The MLflow database password lives in an external file-backed
  Compose secret; do not read it.
- Never delete or recreate Docker volumes (`mlflow_db_data`, `mlflow_artifacts`,
  `monitoring_data`), never run `docker compose down -v`, `docker volume rm`, or
  `docker system prune`, and never reset PostgreSQL or MLflow data.

## Model and serving safety

- Never train, download, register, promote, deploy, or assign a champion alias
  without explicit acceptance criteria and user approval.
- Keep production/MLflow serving fail-closed: no approved champion means no
  serving. Development dummy inference must remain explicitly labelled dummy and
  must never be used for production inference.
- Never invent metrics, model results, API contracts, or business outcomes.
  Historical/documented metrics are not new evaluations or acceptance evidence.
- Use FastAPI's generated OpenAPI as the source of truth for frontend API
  contracts. Keep aggregate-only monitoring free of ticket payloads.

## Workflow

- Implement requested changes directly; prefer minimal, maintainable edits.
- Run focused tests first, then relevant regression tests. Run Ruff and Python
  compilation checks. Report exact commands and results; do not claim runtime
  validation that was not performed.
- Prefer local, reproducible, non-destructive workflows. Document assumptions and
  unresolved issues in the chapter report instead of hiding them.
