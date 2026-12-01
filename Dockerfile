FROM python:3.11-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=8080

WORKDIR /app

# Install runtime deps first so the layer is cached when only code changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code.
COPY app ./app

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8080

# Cloud Run injects PORT (8080 by default); docker-compose maps 8000 -> 8080.
# Cloud deploys have no Claude CLI on PATH, so the planner falls back to the
# OpenAI-compatible LLM. LLM_API_KEY comes from Secret Manager at runtime.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
