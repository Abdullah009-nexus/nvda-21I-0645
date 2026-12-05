FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src:/app \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    EVIDENCE_PATH=/evidence \
    MODELS_PATH=/models \
    DATASET_PATH=/data/nvda.csv

WORKDIR /app

# runtime dependencies plus the two packages `make test` needs inside the deployment
COPY requirements.txt .
# the cache mount keeps downloaded wheels between builds, so a slow or dropped connection resumes
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --default-timeout=120 --retries=10 -r requirements.txt pytest==9.2.0 httpx==0.29.0

COPY pyproject.toml ./
COPY src ./src
COPY mock ./mock
COPY scripts ./scripts
COPY tests ./tests

# unprivileged user; state lives in named volumes mounted at /evidence, /models, /mlflow
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /evidence /models /data /mlflow \
    && chown -R app:app /evidence /models /data /mlflow /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["uvicorn", "nvda.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]



