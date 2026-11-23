# One image for the API (Day 11) and the dashboard (Day 13); Ollama runs on the host (Mac GPU).
# Data, models and the ATT&CK KB are mounted read-only at run time, never baked in, and .env is
# excluded by .dockerignore: secrets reach the container only as environment variables.
FROM python:3.12-slim

# LightGBM needs the GNU OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
COPY migrations ./migrations
COPY alembic.ini ./
COPY .streamlit ./.streamlit
RUN uv sync --locked --no-dev

# Host files may be private (mode 600) and COPY keeps that; the app user must be able to read
# the code (but not write it).
RUN chmod -R a+rX /app && useradd --uid 10001 --no-create-home app
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["ae", "api", "--host", "0.0.0.0", "--port", "8000"]
