# Data Simulation and dbt Image (~220MB)

FROM python:3.13-slim AS builder

WORKDIR /app

# Install git (required for some dependencies)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Create virtual environment and install dependencies
COPY pyproject.toml .
RUN uv venv /opt/venv && \
    uv pip install --python /opt/venv/bin/python -r pyproject.toml --extra data

# Production image
FROM python:3.13-slim

WORKDIR /app

# Install git (required for dbt deps)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy virtual environment from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application code and config
COPY src/ ./src/
COPY config.yaml .
COPY dbt/ ./dbt/
COPY scripts/ ./scripts/
RUN chmod +x ./scripts/run_data_pipeline.sh

# Create non-root user
RUN useradd -m -u 1000 datauser && chown -R datauser:datauser /app
USER datauser

# Environment variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    DBT_PROFILES_DIR=/app/dbt

# Run data pipeline (data simulation + dbt)
ENTRYPOINT ["./scripts/run_data_pipeline.sh"]
