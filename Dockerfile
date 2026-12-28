FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /bin/uv

ENV PYTHONUNBUFFERED=1
WORKDIR /app

# Slim image by default. The ml image adds "--group ml" (see compose.yaml).
ARG SYNC_ARGS="--no-dev"

# Dependencies first: this layer is cached until pyproject.toml or uv.lock change
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-install-project ${SYNC_ARGS}

COPY src ./src
RUN uv sync --locked ${SYNC_ARGS}

# Run as a normal user, not root. It also owns the model cache folder.
RUN useradd --create-home app \
    && mkdir -p /home/app/.cache/huggingface \
    && chown -R app:app /home/app
USER app
ENV HF_HOME=/home/app/.cache/huggingface

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "ai_support_desk.api:app", "--host", "0.0.0.0", "--port", "8000"]