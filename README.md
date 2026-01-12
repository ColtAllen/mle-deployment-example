# Customer Group Profitability Prediction Pipeline

[![CI](https://github.com/colt-allen/code-challenge/actions/workflows/ci.yml/badge.svg)](https://github.com/colt-allen/code-challenge/actions/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-94%25-brightgreen)](tests/)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue.svg)](https://www.python.org/downloads/)
[![Deployed](https://img.shields.io/badge/API-Live-brightgreen)](https://code-challenge-api-887551700802.europe-west3.run.app/schema/rapidoc)

A production-ready ML pipeline for predicting which customer group will be most profitable after a marketing campaign. Built on GCP with scale-to-zero architecture.

> **Business Impact**: This model generates **632% profit lift** over baseline targeting, turning a -€6,100 loss into +€32,450 profit on the test set.

---

## Key Metrics

| Metric | Value |
|--------|-------|
| Model Accuracy | 59% |
| Profit Lift | 632% vs random baseline |
| Targeting Accuracy | 77% on profitable campaigns |
| Monthly Infrastructure Cost | ~€13 |
| API Latency | <500ms |

---

## Challenge Requirements

### Engineering Challenge

| Requirement | Implementation | Evidence |
|-------------|----------------|----------|
| **High-level architecture diagram** | Mermaid flowchart | [Architecture](#architecture) |
| **Sequence diagram** | Mermaid sequenceDiagram | [Sequence Diagram](#sequence-diagram) |
| **Backend with prediction APIs** | Litestar on Cloud Run | [Live API](https://code-challenge-api-887551700802.europe-west3.run.app/schema/rapidoc) |
| **OOP & design patterns** | Strategy, Factory, Repository, DI | [Design Patterns](#design-patterns--oop) |
| **Clean coding approaches** | Type hints, msgspec validation, ruff/mypy | [Code Quality](#code-quality-improvements) |
| **Unit testing setup** | pytest with fixtures and mocks | [Testing Strategy](#testing-strategy) |

### ML Challenge

| Requirement | Result |
|-------------|--------|
| What % had Group 1 profitable? | 48% |
| What % had Group 2 profitable? | 30% |
| What % had neither profitable? | 22% |
| Predictive model | CatBoost multi-class classifier |
| Improvement estimate | 632% profit lift over random |

See [notebooks/model_tuning.ipynb](notebooks/model_tuning.ipynb) for detailed analysis.

---

## Architecture

### High-Level Overview

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Cloud          │    │                 │    │                 │
│  Scheduler      │───▶│  Data Sim Job   │───▶│    BigQuery     │
│  (trigger)      │    │  (Cloud Run)    │    │    (raw)        │
└─────────────────┘    └─────────────────┘    └────────┬────────┘
                                                       │
                                                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Vertex AI      │◀───│  Training Job   │◀───│    dbt Models   │
│  (experiments)  │    │  (Cloud Run)    │    │    (marts)      │
└─────────────────┘    └────────┬────────┘    └─────────────────┘
                                │
                                ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   API Client    │◀───│  Prediction API │◀───│  Cloud Storage  │
│                 │    │  (Cloud Run)    │    │  (model.cbm)    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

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

> **Why dbt over Python ETL?** SQL-based transformations are accessible to analysts, data quality tests are declarative, and lineage is automatic. This makes the pipeline maintainable by a broader team.

---

## Data Pipeline & ML Lifecycle

### Data Simulation Job (`src/data_etl/`)

The ETL job simulates production data ingestion with configurable drift:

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

dbt transforms raw data into ML-ready features with built-in quality gates:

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
-- 3. Label distribution shift > 10%
```

> **Why conditional retraining?** Avoids unnecessary compute costs by only training when data drift is detected. This pattern scales to production without wasting resources on redundant model updates.

### Vertex AI Integration

Vertex AI provides the MLOps backbone for experiment tracking and model governance:

| Component | Purpose | Status |
|-----------|---------|--------|
| **Experiments** | Track training runs, metrics, and hyperparameters | Implemented |
| **Model Registry** | Model artifact versioning with lineage tracking | Implemented |
| **Hyperparameter Tuning** | Distributed search with early stopping | Future |
| **Model Monitoring** | Concept drift and prediction distribution tracking | Future |

```python
# Training job logs to Vertex AI
aiplatform.init(experiment="customer-profitability")
aiplatform.start_run(run_name=f"train-{timestamp}")
aiplatform.log_params({"k_folds": 5, "early_stopping": 20})
aiplatform.log_metrics({"accuracy": 0.59, "profit_lift": 6.32})
aiplatform.log_model(model, artifact_id="catboost-model")
aiplatform.end_run()
```

> **Why Vertex AI?** Native GCP integration eliminates MLflow infrastructure overhead while providing enterprise-grade experiment tracking, model lineage, and audit trails required for production ML systems.

> **Current vs Managed Endpoint**: The API currently loads models from GCS at startup. Vertex AI managed endpoints would provide auto-scaling, A/B testing, and canary deployments, but require a custom serving container for CatBoost (not natively supported). This is a desirable production enhancement.

### Hyperparameter Optimization

Hyperparameter tuning was tested in the experiment notebook but not prioritized for this challenge because:

1. **Training data size**: With ~2,000 samples, extensive hyperparameter search risks overfitting
2. **Challenge timeline**: Focus was on end-to-end architecture over model tuning
3. **Marginal gains**: Early experiments showed <2% accuracy improvement with 10x compute cost

For production, **Vertex AI Hyperparameter Tuning** provides distributed search with early stopping and native integration with Experiments for run tracking.

---

## GCP Cost Analysis

| Service | Usage | Monthly Cost |
|---------|-------|--------------|
| Cloud Run (API) | Scale 0-10 instances, ~1hr/day active | ~€3 |
| Cloud Run (Jobs) | 2 jobs, ~5min/day each | ~€1 |
| BigQuery | 10GB storage, 1TB queries | ~€5 |
| Cloud Storage | 100MB models + data | <€1 |
| Artifact Registry | 3 images, 5 versions retained | ~€2 |
| Cloud Scheduler | 3 triggers | <€1 |
| Vertex AI | Experiments + Model Registry | ~€0 |
| **Total** | | **~€13/month** |

> **Why scale-to-zero?** Cloud Run's pay-per-use model reduces costs to ~€13/month while maintaining production SLAs. For a demo/interview context this is ideal; in production with higher traffic, costs scale linearly with usage.

---

## Quick Start

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (fast Python package manager)
- Docker (optional, for containerized runs)
- GCP account (for cloud deployment)
- Terraform 1.5+ (for infrastructure)

### Local Development

```bash
# Clone and setup
git clone <repo-url>
cd code-challenge

# Create virtual environment and install dependencies with uv
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"

# Run tests
pytest tests/unit -v

# Start API locally
uvicorn src.serving.app:app --reload --port 8000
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
terraform plan -var-file=prod.tfvars

# Deploy infrastructure
terraform apply -var-file=prod.tfvars

# Build and push images
docker build -t europe-west3-docker.pkg.dev/<project>/code-challenge/api:latest -f dockerfiles/api.Dockerfile .
docker push europe-west3-docker.pkg.dev/<project>/code-challenge/api:latest
```

---

## Configuration System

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

## Code Quality Improvements

This project started with AI-generated scaffolding and was refactored for production readiness. [Radon complexity metrics](https://radon.readthedocs.io/) quantify the improvements:

| Metric | AI-Generated | After Refactoring | Improvement |
|--------|--------------|-------------------|-------------|
| Lines of Code | 1,321 | 680 | -48% |
| Cyclomatic Complexity (main.py) | 18 | 1 | -94% |
| Estimated Effort (hours) | 7,250 | 2,122 | -71% |
| Estimated Bugs | 0.63 | 0.23 | -63% |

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

> **Why Litestar over FastAPI?** Litestar provides built-in dependency injection and msgspec integration, reducing boilerplate while maintaining full OpenAPI compatibility. The lifespan management pattern provides cleaner model loading semantics.

---

## Business Impact & ML Summary

### Executive Summary

```
┌─────────────────────────────────────────────────────────────────┐
│  MODEL IMPACT: From -€6,100 Loss → +€32,450 Profit              │
│  ════════════════════════════════════════════════════════════   │
│                                                                 │
│   632% Profit Lift        │     77% Targeting Accuracy          │
│   vs random baseline      │     on profitable campaigns         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### Campaign Distribution

```mermaid
pie title Campaign Profitability Distribution
    "Group 1 Profitable" : 48
    "Group 2 Profitable" : 30
    "Neither Profitable" : 22
```

### Payoff Matrix

Understanding why profit metrics matter more than accuracy:

| Decision | Actual: Group 1 | Actual: Group 2 | Actual: Neither |
|----------|-----------------|-----------------|-----------------|
| Target G1 | **+€100** | -€50 | **-€100** |
| Target G2 | -€50 | **+€100** | **-€100** |
| Skip | €0 | €0 | €0 |

**Key Insight**: The model's value isn't in 59% accuracy—it's in **avoiding €100 losses** when neither group is profitable. By correctly identifying "skip" scenarios, the model prevents marketing waste.

### Metrics Summary

| Metric | Value | Business Meaning |
|--------|-------|------------------|
| Accuracy | 59% | Correct predictions overall |
| Model Profit | +€32,450 | Total profit on test set |
| Baseline Profit | -€6,100 | Random 1/3 targeting |
| **Profit Lift** | **632%** | ROI improvement vs no model |
| Targeting Accuracy | 77% | Correct targeting when profitable |

> **Why profit-aware metrics?** In marketing, not all errors are equal. Targeting the wrong profitable group costs €50, but targeting when neither is profitable costs €100. The model is optimized to minimize costly mistakes.

---

## Testing Strategy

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

## Future Work

### High Priority (Production Readiness)

- Vertex AI Managed Endpoint with custom CatBoost serving container (auto-scaling, A/B testing)
- Vertex AI Model Monitoring for concept drift and prediction distribution tracking
- Staging environment via Terraform workspaces

### Medium Priority (Scale)

- Batch prediction endpoint optimization for large datasets
- Feature store (Feast) for training-serving skew prevention
- A/B testing framework for model comparison in production

### Low Priority (Enterprise)

- VPC Service Controls for data isolation
- Distributed tracing with OpenTelemetry
- Multi-region deployment for latency optimization

---

## Development

### Code Quality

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
dbt run               # Run transformations
dbt test              # Data quality tests
dbt docs generate     # Generate documentation
dbt docs serve --port 8080  # Serve docs locally (includes lineage graphs)
```

---

## License

MIT License - See [LICENSE](LICENSE) for details.
