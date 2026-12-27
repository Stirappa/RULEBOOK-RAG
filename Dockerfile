FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    HF_HOME=/cache/huggingface \
    PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /app

# dependencies first (cached layer); CPU-only torch comes from the index in pyproject.toml
COPY pyproject.toml README.md ./
COPY uv.lock* ./
RUN uv sync --no-dev --extra ui --no-install-project

COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
COPY eval ./eval
RUN uv sync --no-dev --extra ui

EXPOSE 8000 7860

# download the frozen PDF, parse + embed (cached in the data volume), then serve the API
CMD ["sh", "-c", "python scripts/download_data.py && python scripts/build_index.py && uvicorn f1rag.api:app --host 0.0.0.0 --port 8000"]
