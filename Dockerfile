# CPU-only LLM Serving Bench container (FastAPI SSE + Paged KV + Continuous Batching)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    LSB_THREADS=4 \
    LSB_MAX_BATCH=4 \
    LSB_MAX_QUEUE=2 \
    LSB_MAX_EST_WAIT_MS=4000 \
    LSB_QUEUE_POLICY=sjf

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY bench ./bench
COPY server ./server
COPY scripts ./scripts
COPY tests ./tests

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)" || exit 1

# One-command smoke launch (no external weights needed):
#   docker run -p 127.0.0.1:8000:8000 -e LSB_TINY_SMOKE=1 llm-serving-bench
# Or mount real weights:
#   docker run -p 127.0.0.1:8000:8000 -v ./.models:/app/.models llm-serving-bench
CMD ["python", "-m", "server.app", "--host", "0.0.0.0", "--port", "8000"]
