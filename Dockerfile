# BizOracle backend (FastAPI) with its verified runtime data and trained models.
# Build context: the repository root. Render builds this from Git (render.yaml); no local Docker is needed.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# XGBoost needs the OpenMP runtime, which the slim image does not include.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# The data libraries are pinned to the versions the data and models were validated with on the development laptop.
COPY requirements.txt .
RUN pip install -r requirements.txt pandas==3.1.0 numpy==2.4.6 pyarrow==26.0.0

# Runtime code only: no generator, evaluation, tests, docs or frontend.
COPY core core
COPY analytics analytics
COPY agents agents
COPY ml ml
COPY backend backend
COPY pipeline/__init__.py pipeline/__init__.py
COPY pipeline/ingestion pipeline/ingestion
COPY pipeline/quality pipeline/quality

# Runtime data: exactly the inputs analytics.data.load_dataset verifies (SHA-256 against the validation summary).
COPY data/processed/fashion_retail data/processed/fashion_retail
COPY data/quality_reports/fashion_retail/cleaning/cleaning_log.parquet \
     data/quality_reports/fashion_retail/cleaning/cleaning_log.parquet
COPY data/quality_reports/fashion_retail/validation/validation_summary.json \
     data/quality_reports/fashion_retail/validation/validation_summary.json

RUN useradd --create-home --uid 10001 app && chown -R app:app /app
USER app

EXPOSE 8000
# One worker: the Analyst registry, the usage limits and the rate governor are per process.
CMD ["sh", "-c", "exec uvicorn backend.app.main:create_app --factory --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
