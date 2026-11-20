FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home --uid 10001 mlflow \
    && mkdir -p /mlflow/artifacts \
    && chown -R mlflow:mlflow /mlflow

WORKDIR /mlflow
COPY mlops/mlflow_server_entrypoint.py /usr/local/bin/mlflow-server-entrypoint.py
RUN python -m pip install --no-cache-dir \
    "mlflow==3.17.2" "psycopg2-binary==2.9.11"

USER mlflow
EXPOSE 5000
ENTRYPOINT ["python", "/usr/local/bin/mlflow-server-entrypoint.py"]
CMD ["--host", "0.0.0.0", "--port", "5000", "--artifacts-destination", "/mlflow/artifacts", "--allowed-hosts", "localhost:*,127.0.0.1:*,mlflow:5000"]
