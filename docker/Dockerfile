# Handwriting MCP server, HTTP mode (CPU is enough for generating handwriting).
# The repository folder is mounted at /app (code, base model, your models/styles/templates), so updating =
# git pull + restart; rebuilding is only needed when requirements.txt changes.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libcairo2 poppler-utils \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    HANDWRITING_HOME=/app \
    HANDWRITING_OUT=/app/out/generated \
    HANDWRITING_DEVICE=cpu

WORKDIR /app
EXPOSE 8770
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 CMD ["python", "-m", "handwriting.healthcheck"]
# downloads the base model on first start if it is missing (no-op otherwise)
CMD ["sh", "-c", "python scripts/download_base_model.py && exec python -m handwriting.server --http --port 8770"]
