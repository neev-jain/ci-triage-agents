# Web demo image. Build: docker build -t ci-triage .   Run: see docker-compose.yml
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /uvx /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# Dependencies first, so code changes don't reinstall them (Docker layer caching)
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --group demo --no-install-project

COPY src ./src
COPY config ./config
COPY demo ./demo
RUN uv sync --locked --no-dev --group demo

# Run as an unprivileged user, never root
RUN useradd --create-home app && mkdir -p /app/.cache && chown -R app /app/.cache
USER app
ENV PATH="/app/.venv/bin:$PATH"

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "demo/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
