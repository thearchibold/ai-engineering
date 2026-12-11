# The API (app.py + engine/). Ollama, Qdrant and Redis run as their own containers, see
# ../docker-compose.yml. Training (mlx-lm, the "train" extra) is Mac-only and not included.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.10.10 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project --no-dev

COPY app.py ./
COPY engine engine
ENV PATH="/app/.venv/bin:$PATH"
# ponytail: runs as root: ./data is a bind mount the indexer writes to, and its owner differs per host
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
