ARG PYTHON_IMAGE=python:3.11-slim

FROM ${PYTHON_IMAGE} AS builder

ENV VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
RUN python -m venv /opt/venv
COPY requirements-mlops.txt ./requirements-mlops.txt
COPY backend/requirements.txt ./backend/requirements.txt
RUN python -m pip install --no-cache-dir -r backend/requirements.txt

FROM ${PYTHON_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:$PATH" \
    ACSS_MONITORING_DB=/var/lib/acss-monitoring/acss-monitoring.sqlite3

ARG VCS_REF=unknown
ARG VCS_BRANCH=unknown
ARG SOURCE_URL=unknown
ARG BUILD_DATE=unknown
ARG WORKFLOW_RUN_ID=unknown
ARG VERSION=unreleased

LABEL org.opencontainers.image.title="ACSS Backend" \
      org.opencontainers.image.description="ACSS classification API and monitoring backend" \
      org.opencontainers.image.source="${SOURCE_URL}" \
      org.opencontainers.image.revision="${VCS_REF}" \
      org.opencontainers.image.ref.name="${VCS_BRANCH}" \
      org.opencontainers.image.created="${BUILD_DATE}" \
      org.opencontainers.image.version="${VERSION}" \
      com.acss.python.version="3.11" \
      com.acss.workflow.run-id="${WORKFLOW_RUN_ID}"

RUN groupadd --gid 10001 acss \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin acss \
    && mkdir -p /var/lib/acss-monitoring /var/lib/acss-tickets \
    && chown -R 10001:10001 /var/lib/acss-monitoring /var/lib/acss-tickets

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY backend/app ./backend/app
COPY alembic.ini ./alembic.ini
COPY scripts/bootstrap_ticket_db.py ./scripts/bootstrap_ticket_db.py
COPY ai_engine/classification ./ai_engine/classification
COPY ai_engine/rag ./ai_engine/rag
COPY mlops/__init__.py ./mlops/__init__.py
COPY mlops/evaluation/acceptance.py ./mlops/evaluation/acceptance.py
COPY mlops/evaluation/classification_metrics.py ./mlops/evaluation/classification_metrics.py
COPY mlops/mlflow ./mlops/mlflow

USER 10001:10001
EXPOSE 8000
STOPSIGNAL SIGTERM
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/ready', timeout=3).read()"]

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--timeout-graceful-shutdown", "65"]
