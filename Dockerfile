# syntax=docker/dockerfile:1.7
# Multi-stage Dockerfile for Indonesian E-Commerce ABSA:
# - target `api`       : FastAPI + CPU PyTorch + IndoBERT inference service
# - target `dashboard` : Lightweight Streamlit UI (no PyTorch/Transformers)

FROM python:3.11-slim-bookworm AS base

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PYTHONPATH=/app


FROM base AS api

ARG TORCH_VERSION=2.8.0

# Install the CPU wheel explicitly. Keep torch out of requirements-api.txt so a
# later pip resolution cannot replace this CPU build with a CUDA wheel.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --retries 10 \
    --index-url https://download.pytorch.org/whl/cpu \
    "torch==${TORCH_VERSION}"

COPY requirements-api.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --retries 10 -r requirements-api.txt

# Only the modules imported by the API are copied; model weights are mounted
# read-only by docker compose at runtime.
COPY config/settings.py ./config/settings.py
COPY src/absa_model.py src/preprocessing.py src/review_csv.py src/span_utils.py ./src/
COPY api/ ./api/
RUN printf '' > ./config/__init__.py \
    && printf '' > ./src/__init__.py \
    && printf '' > ./api/__init__.py

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=5)"

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]


FROM base AS dashboard

ENV NLTK_DATA=/app/nltk_data \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none

COPY requirements-dashboard.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --retries 10 -r requirements-dashboard.txt \
    && python -c "import nltk; nltk.download('stopwords', download_dir='/app/nltk_data', quiet=True)"

# Only the modules imported by the dashboard entry point are copied.
COPY app.py .
COPY config/ ./config/
COPY src/review_csv.py src/business_actions.py ./src/
COPY src/services/ ./src/services/
COPY src/ui/ ./src/ui/
COPY test/fixtures/absa_response.json ./test/fixtures/absa_response.json
COPY ["sample review/", "./sample review/"]
RUN printf '' > ./src/__init__.py

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/output/reports \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=5)"

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
