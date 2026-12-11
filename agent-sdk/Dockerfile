# The agent (server.py): HTTP chat for every tenant. Ollama, Qdrant and Redis run as their
# own containers, see docker-compose.yml. Training (mlx-lm) is Mac-only and not included.
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.10.10 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
# Dependencies only (no "train" extra). claude-agent-sdk's Linux wheel bundles the Claude
# Code CLI binary, so no Node.js is needed.
# The cache mount keeps uv's download cache out of the image (it doubled its size).
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-install-project --no-dev

COPY agent.py server.py vector.py constants.py chat.html widget.js ./
RUN useradd --create-home app
USER app
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["python", "server.py"]
