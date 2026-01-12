# Customer Group Profitability Prediction Pipeline
[![Coverage](https://img.shields.io/badge/coverage-94%25-brightgreen)](tests/)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![Deployed](https://img.shields.io/badge/API-Live-brightgreen)](https://code-challenge-api-887551700802.europe-west3.run.app/schema/rapidoc)

A deployed production ML pipeline to target customer groups for marketing campaigns. Built on GCP with scale-to-zero architecture.

## ML Challenge Summary
> **Business Impact**: CatBoost model generates **191% profit lift** over uniform random baseline targeting.
---

### Key Metrics

| Metric | Value |
|--------|-------|
| Model Accuracy | 62% |
| Profit Lift | 191% vs random baseline |
| Targeting Accuracy | 78% on profitable campaigns |
| Monthly Infrastructure Cost | ~€15 |
| API Latency | <500ms |

See  [notebooks/eda.ipynb](notebooks/eda.ipynb) and [notebooks/model_tuning.ipynb](notebooks/model_tuning.ipynb) for detailed analyses.
---

### Engineering Challenge

| Requirement | Implementation | Evidence |
|-------------|----------------|----------|
| **High-level architecture diagram** | Mermaid flowchart | [Architecture](#architecture) |
| **Sequence diagram** | Mermaid sequenceDiagram | [Sequence Diagram](#sequence-diagram) |
| **Backend with prediction APIs** | Litestar on Cloud Run | [Live API](https://code-challenge-api-887551700802.europe-west3.run.app/schema/rapidoc) |
| **OOP & design patterns** | Strategy, Factory, Repository, DI | [Design Patterns](#design-patterns--oop) |
| **Clean coding approaches** | Type hints, msgspec validation, ruff/mypy | [Code Quality](#code-quality-improvements) |
| **Unit testing setup** | pytest with fixtures and mocks | [Testing Strategy](#testing-strategy) |

## Architecture

### High-Level Overview

ADD MERMAID CHART

### Sequence Diagram

```mermaid
sequenceDiagram
    participant Scheduler as Cloud Scheduler
    participant DataJob as Data Sim Job
    participant BQ as BigQuery
    participant dbt as dbt Models
    participant TrainJob as Training Job
    participant VAI as Vertex AI
    participant GCS as Cloud Storage
    participant API as Prediction API
    participant Client as API Client

    Scheduler->>DataJob: Trigger weekly
    DataJob->>BQ: Write synthetic data (bq_raw)

    Note over dbt: dbt run
    dbt->>BQ: Transform to marts
    dbt->>BQ: Calculate drift metrics (dim_feature_metadata)

    alt RETRAIN_FLAG = TRUE
        Scheduler->>TrainJob: Trigger training
        TrainJob->>BQ: Load mart_features, mart_targets
        TrainJob->>TrainJob: K-fold CV + final training
        TrainJob->>VAI: Log metrics to Experiments
        TrainJob->>VAI: Register model version
        TrainJob->>GCS: Upload model.cbm
    end

    Client->>API: POST /predict
    API->>GCS: Load model (on startup)
    API->>Client: Return prediction
```

> **Why dbt over Python for feature transformation?** SQL-based transformations are accessible to analysts, data quality tests are declarative, and lineage is automatic. This makes the pipeline maintainable by a broader team.

---

## Data Pipeline & ML Lifecycle

### Data Simulation Job (`src/data_etl/`)

The ETL job simulates weekly production data ingestion with configurable drift:

```python
# Generates synthetic samples via bootstrap sampling
# 30% probability of introducing data drift (nulls, distribution shifts)
python -m src.data_etl.main --config config.yaml --n-samples 1000
```

| Component | Purpose |
|-----------|---------|
| `data_generation.py` | Bootstrap sampling from original dataset |
| `bigquery.py` | BigQuery client with CRUD operations |
| `main.py` | Cloud Run Job entry point |

### dbt Transformation Layer (`dbt/`)

dbt transforms raw data into ML-ready features with quality testing:

```
bq_raw (ingested) → stg_raw (cleaned) → mart_features + mart_targets (training)
                                      → dim_feature_metadata (drift metrics)
```

| Model | Type | Purpose |
|-------|------|---------|
| `stg_raw` | View | Type casting, column standardization |
| `mart_features` | Table | 67 pre-campaign features for training |
| `mart_targets` | Table | Target labels + post-campaign data |
| `dim_feature_metadata` | Table | Per-batch statistics, drift detection, **RETRAIN_FLAG** |

### Conditional Retraining

The training job checks `dim_feature_metadata.RETRAIN_FLAG` before training:

```sql
-- RETRAIN_FLAG = TRUE when:
-- 1. First batch (no prior model)
-- 2. Feature drift detected (Z-score > threshold)
-- 3. Feature values outside previous range used for training
-- 4. Label distribution shift > 10%
```

> **Why conditional retraining?** Avoids unnecessary compute costs by only training when data drift is detected. This pattern scales to production without wasting resources on redundant model updates.

### Vertex AI Integration

Vertex AI provides the MLOps backbone for experiment tracking and model governance:

| Component | Purpose | Status |
|-----------|---------|--------|
| **Experiments** | Track training runs, metrics, and hyperparameters | Implemented |
| **Model Registry** | Model artifact versioning with lineage tracking | Implemented |
| **Hyperparameter Tuning** | Distributed search with early stopping | On Hold |
| **Model Monitoring** | Concept drift and prediction distribution tracking | Future |

> **Why Vertex AI?** Managed GCP tracking registry provides enterprise-grade experiment logging, model lineage, and audit trails for production ML systems.

### Hyperparameter Optimization
Hyperparameter tuning was tested in the experiment notebook but not prioritized for this challenge because:

1. **Marginal Gains**: Early experiments showed <2% accuracy improvement with 10x compute cost
2. **Simplify Production Deployment**: Focus was rapid deployment, low-cost architecture over model tuning

For future consideration, **Vertex AI Hyperparameter Tuning** provides distributed search with early stopping and native integration with Experiments for run tracking.

---

## GCP Cost Analysis

| Service | Usage | Monthly Cost |
|---------|-------|--------------|
| Cloud Run (API) | Scale 0-10 instances, ~1hr/day active | ~€3 |
| Cloud Run (Jobs) | 2 jobs, ~5min/day each | ~€2 |
| BigQuery | 10GB storage, 1TB queries | ~€5 |
| Cloud Storage | 100MB models + data | <€1 |
| Artifact Registry | 3 images, 5 versions retained | ~€2 |
| Cloud Scheduler | 2 triggers | <€1 |
| Vertex AI | Experiments + Model Registry | ~€1 |
| **Total** | | **~€15/month** |

> **Why scale-to-zero?** Cloud Run's pay-per-use model reduces costs to ~€13/month while maintaining production SLAs. For a demo this is ideal; in production with higher traffic, costs scale linearly with usage.

---

## Quick Start

### Prerequisites

- Python 3.13+
- [uv](https://docs.astral.sh/uv/) (fast Python package manager)
- Docker (optional, for containerized runs)
- GCP account (optional, for cloud deployment)
- Terraform 1.5+ (optional, for managing cloud infrastructure as code)

### Local Development

```bash
# Clone or download repo and go to project folder
cd code-challenge

# Create virtual environment and install dependencies with uv
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Run tests
pytest tests/unit -v

# Start API locally in CLI
litestar --app src.serving.app:app
```

### CLI Commands

All pipeline components support CLI overrides from config values:

```bash
# Training with custom config
python -m src.training.main --config config.yaml

# Override specific values
python -m src.training.main --k-folds-cv 10 --langevin --no-verbose

# Data ETL
python -m src.data_etl.main --config config.yaml --n-samples 500
```

### Full GCP Deployment

```bash
cd terraform

# Initialize and plan
terraform init
terraform plan

# Deploy infrastructure
terraform apply

# Build and push images to cloud Run jobs
docker build -t europe-west3-docker.pkg.dev/<project>/code-challenge/api:latest -f dockerfiles/api.Dockerfile .
docker push europe-west3-docker.pkg.dev/<project>/code-challenge/api:latest

# Run terraform again to sync state with cloud env 
terraform apply
```

---

## Configuration Management

**Single source of truth**: `config.yaml` provides all configuration with environment-specific overrides.

**CLI overrides**: Auto-generated from msgspec structs for type-safe validation.

```yaml
# config.yaml (excerpt)
gcp:
  project_id: colt-allen-code-challenge
  region: europe-west3

training:
  categorical_features: [c_5, c_6, c_7, c_8, c_24]
  k_folds_cv: 5
  metric_payoff:
    correct_target: 100
    wrong_target: -50
    wrong_no_target: -100

catboost:
  loss_function: MultiClass
  early_stopping_rounds: 20
  langevin: true
```

> **Why msgspec over Pydantic?** msgspec provides 10x faster serialization, struct immutability by default, and cleaner validation errors. For high-throughput APIs, this performance difference matters.

---

## Code Quality Metrics
This project started with AI-generated scaffolding and was refactored for production readiness. [Radon complexity metrics]([https://radon.readthedocs.io/](https://radon.readthedocs.io/en/latest/intro.html)) quantify the human improvements made to the training module:

| Metric | AI-Generated | After Refactoring | Improvement |
|--------|--------------|-------------------|-------------|
| Lines of Code | 1,321 | 680 | -48% |
| Cyclomatic Complexity (main.py) | 18 | 1 | -94% |

Full analysis: [docs/code_metrics/](docs/code_metrics/)

---

## Design Patterns & OOP

### Patterns Implemented

| Pattern | Implementation | Purpose |
|---------|----------------|---------|
| **Strategy** | `config.yaml` + CLI overrides | Swap configurations without code changes |
| **Factory** | `load_model_from_gcs()` | Abstract model instantiation from usage |
| **Repository** | `GCSClient`, `BigQueryClient` | Decouple data access from business logic |
| **Dependency Injection** | Litestar lifespan + `app.state` | Inject model at startup, testable |
| **Data Transfer Objects** | msgspec Structs | Type-safe, validated data containers |

### Clean Code Practices

- **Single Responsibility**: Separate modules for ETL (`src/data_etl/`), training (`src/training/`), serving (`src/serving/`)
- **Type Safety**: Full mypy strict mode enforcement across all modules
- **Immutability**: msgspec `Struct` with frozen semantics for configuration objects
- **Configuration as Code**: All settings in version-controlled `config.yaml`

### Test Structure

```
tests/
├── unit/                    # Fast, isolated tests
│   ├── test_common.py       # Config loading, GCS client
│   ├── test_training.py     # Model training functions
│   └── test_serving.py      # API routes, prediction logic
├── integration/             # End-to-end pipeline tests
├── fixtures/                # Sample data, mock configs
└── conftest.py              # Shared fixtures, mock factories
```

### Testing Patterns

| Pattern | Example | Location |
|---------|---------|----------|
| **Fixtures** | `sample_features_df`, `mock_gcs_client` | `conftest.py` |
| **Mocking** | `@patch` for GCS, BigQuery, Vertex AI | `test_training.py` |
| **Parametrized** | Multiple input scenarios | `test_serving.py` |
| **Isolation** | No external dependencies in unit tests | All unit tests |

### Running Tests

```bash
# Unit tests only
pytest tests/unit -v

# Integration tests
pytest tests/integration -v

# With coverage report
pytest --cov=src --cov-report=html

# Specific markers
pytest -m "not slow" tests/
```

---

## API Reference

**Live API**: <https://code-challenge-api-887551700802.europe-west3.run.app>

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/predict/batch` | POST | API Key | Batch predictions (1-100 samples) |
| `/predict/demo` | GET | None | Demo with random data |
| `/predict/example-request` | GET | None | Example request payload |
| `/health` | GET | None | Health check |
| `/schema/rapidoc` | GET | None | Interactive API docs |

> **Why Litestar over FastAPI?** Litestar provides built-in dependency injection and msgspec integration, reducing boilerplate while maintaining full OpenAPI compatibility. The lifespan management pattern provides cleaner model loading semantics.

### Example Request

```bash
# Demo prediction (no auth required)
curl -s https://code-challenge-api-887551700802.europe-west3.run.app/predict/demo

# Batch prediction
curl -X POST "https://code-challenge-api-887551700802.europe-west3.run.app/predict/batch" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{"predictions": [{"g1_1": 45.2, "g1_2": 12.8, ..., "c_27": 33.1}]}'
```

### Example Response

```json
{
  "prediction": 2,
  "interpretation": "group_2",
  "model_version": null,
  "timestamp": "2026-01-12T00:49:29.603876+00:00"
}
```

---

## Project Structure

```
├── src/
│   ├── common/              # Shared config, GCS client, CLI utils
│   ├── data_etl/            # Data simulation and BigQuery writes
│   ├── serving/             # Litestar API application
│   └── training/            # CatBoost training pipeline
├── dbt/
│   └── models/              # Staging and mart SQL transformations
├── terraform/               # GCP infrastructure as code
├── dockerfiles/             # Container images (api, ml, data)
├── tests/                   # Unit and integration tests
├── notebooks/               # EDA and model tuning analysis
├── docs/                    # PRD, architecture, code metrics
└── config.yaml              # Central configuration
```

---

## Development

### Code Quality Pre-commit and CI/CD Checks

```bash
# Format and lint
ruff format . && ruff check . --fix

# Type checking
mypy src/

# Security scan
bandit -r src/ -ll
```

### dbt

```bash
cd dbt
dbt deps              # Install packages
dbt compile           # Generate executable SQL
dbt run               # Run transformations
dbt test              # Data quality tests
dbt docs generate     # Generate documentation
dbt docs serve --port 8080  # Serve docs locally (includes lineage graphs)
```

---

## License

Boost Software License - See [LICENSE](LICENSE) for details.
