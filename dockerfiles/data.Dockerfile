# Data Simulation and dbt Image (~220MB)

FROM python:3.13-slim as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Create virtual environment
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir ".[data]"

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
