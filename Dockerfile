# syntax=docker/dockerfile:1.7
# ---------- stage 1: build the venv, the corpus and the index with uv ----------
FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim AS builder
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app

# dependencies first (cached layer while only the code changes)
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --no-install-project
COPY src ./src
COPY scripts ./scripts
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev

# The corpus is generated (it is not in git): API docs of the stdlib and of the packages
# installed in this venv, then indexed with positions. Both end up inside the image.
RUN .venv/bin/python scripts/build_corpus.py --out /app/data/pydocs \
        --packages stdlib fastapi starlette pydantic pydantic_settings uvicorn httpx httpcore \
                   anyio jinja2 markupsafe rich typer click pygments numpy \
 && .venv/bin/findex index /app/data/pydocs --out /app/index.bin --positions --executor serial

# ---------- stage 2: slim runtime, non-root ----------
FROM python:3.13-slim-bookworm AS runtime
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin findex
WORKDIR /app
COPY --from=builder --chown=findex:findex /app/.venv /app/.venv
COPY --from=builder --chown=findex:findex /app/data /app/data
COPY --from=builder --chown=findex:findex /app/index.bin /app/index.bin
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    INDEX_PATH=/app/index.bin \
    PORT=8000
USER findex
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=20s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=2)"
# shell form so ${PORT} from the platform is expanded
CMD findex serve --host 0.0.0.0 --port ${PORT} --workers ${WEB_CONCURRENCY:-1}
