# Prediction API image for the Home Credit Default Risk model.
#
# Build from the REPOSITORY ROOT (the build context must include deployment/):
#     docker build -f deployment/Dockerfile -t credit-risk-api .
#
# The model is baked into the image from deployment/model/ (model.joblib +
# feature_metadata.json, see deployment/model/README.md). To use another model
# without rebuilding, mount it over /app/model:
#     docker run -p 8000:8000 -v "$PWD/models:/app/model" -e MODEL_URI=/app/model/xgb.joblib credit-risk-api
FROM python:3.12-slim

# libgomp1 = OpenMP runtime required by xgboost
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MLFLOW_DISABLE_AGENT_HINT=1

WORKDIR /app
COPY deployment/requirements.txt .
RUN pip install -r requirements.txt

COPY deployment/app.py .
COPY deployment/model/ ./model/

ENV MODEL_URI=/app/model/model.joblib \
    FEATURE_METADATA_PATH=/app/model/feature_metadata.json \
    MODEL_METRICS_PATH=/app/model/metrics.json \
    MODEL_VERSION=xgb-champion-v1 \
    DECISION_THRESHOLD=0.5 \
    MAX_BATCH_SIZE=5000

# run as a non-root user
RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
