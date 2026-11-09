FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
COPY backend/requirements.txt ./requirements.txt
COPY backend/requirements-embeddings.txt ./requirements-embeddings.txt
COPY backend/requirements-mlops.txt ./requirements-mlops.txt
RUN pip install --no-cache-dir -r requirements.txt
ARG INSTALL_DENSE_EMBEDDINGS=false
ARG INSTALL_MLFLOW_CLIENT=true
RUN if [ "$INSTALL_DENSE_EMBEDDINGS" = "true" ]; then pip install --no-cache-dir -r requirements-embeddings.txt; fi \
    && if [ "$INSTALL_MLFLOW_CLIENT" = "true" ]; then pip install --no-cache-dir -r requirements-mlops.txt; fi
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/data/knowledge /cache/huggingface \
    && chown -R app:app /app /cache
COPY --chown=app:app backend/docker_entrypoint.py ./docker_entrypoint.py
COPY --chown=app:app backend/app ./app
COPY --chown=app:app backend/models ./models
COPY --chown=app:app backend/data ./data
COPY --chown=app:app mlops ./mlops
USER app
EXPOSE 8000
ENTRYPOINT ["python", "/app/docker_entrypoint.py"]
