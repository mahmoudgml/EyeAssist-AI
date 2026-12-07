FROM python:3.12-slim

WORKDIR /app

# Install curl for optional model cache initialization and healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src
COPY scripts ./scripts
COPY data ./data

RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -e ".[all]"

ENV EYE_ASSIST_PROFILE=auto \
    EYE_ASSIST_OFFLINE=1 \
    EYE_ASSIST_CACHE_DIR=/app/.cache/hf_models \
    EYE_ASSIST_DB_PATH=/app/runtime_data/personalization.sqlite3 \
    PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/v1/health || exit 1

CMD ["uvicorn", "eye_assist_prediction.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
