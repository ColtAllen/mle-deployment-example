# Product Requirements Document (PRD)
## Customer Group Profitability Prediction — GCP ML Pipeline

**Version:** 1.1
**Date:** 2026-01-07
**Status:** Draft — Pending Review

### Changelog

| Version | Date | Changes |
|---------|------|---------|
| 1.1 | 2026-01-07 | Revised architecture: EvidentlyAI integrated into training job, dbt integrity tests trigger retraining, 30% spurious data injection, materialized views for marts, added hyperparameter optimization and online monitoring to future work |
| 1.0 | 2026-01-07 | Initial draft |

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Problem Statement](#2-problem-statement)
3. [Solution Overview](#3-solution-overview)
4. [Architecture](#4-architecture)
5. [Technical Specifications](#5-technical-specifications)
6. [Infrastructure](#6-infrastructure)
7. [API Specification](#7-api-specification)
8. [Data Pipeline](#8-data-pipeline)
9. [ML Pipeline](#9-ml-pipeline)
10. [Monitoring](#10-monitoring)
11. [Testing](#11-testing)
12. [CI/CD](#12-cicd)
13. [Cost Analysis](#13-cost-analysis)
14. [User Stories](#14-user-stories)
15. [Project Structure](#15-project-structure)
16. [Future Work](#16-future-work)
17. [Appendix](#17-appendix)

---

## 1. Executive Summary

### Objective

Deploy a production-ready ML pipeline to GCP that predicts customer group profitability for marketing campaign targeting. The system ingests customer comparison data, engineers features via dbt, trains a CatBoost classifier, and serves predictions through a public API.

### Scope

- **In Scope:** MVP production deployment with automated pipelines, monitoring, and CI/CD
- **Out of Scope:** Multi-region deployment, real-time streaming, advanced A/B testing

### Key Metrics

| Metric | Current (Notebook) | Production Target |
|--------|-------------------|-------------------|
| Model Accuracy | ~59% | ≥58% |
| Profit Lift vs Baseline | 632% | ≥600% |
| API Latency (p95) | N/A | <500ms |
| Monthly Infrastructure Cost | N/A | <$30 |

### Business Value

The model demonstrates **632% profit improvement** over random targeting:
- **Model profit:** $32,450 (on test set)
- **Baseline profit:** -$6,100
- **Profitable targeting accuracy:** 77.2%

---

## 2. Problem Statement

### Background

Marketing campaigns target customer groups, but predicting which group will be most profitable is challenging. Incorrect targeting results in:
- Wasted marketing spend ($50-100 loss per incorrect target)
- Missed revenue opportunities

### Current State

- CatBoost model trained in Jupyter notebooks
- No automated retraining pipeline
- No production serving infrastructure
- No monitoring for data/model drift

### Desired State

- Automated daily data ingestion and feature engineering
- Drift-triggered model retraining
- Production API for real-time predictions
- Infrastructure-as-code for reproducibility

---

## 3. Solution Overview

### High-Level Architecture

```mermaid
flowchart TB
    subgraph Data["Data Layer"]
        RAW[(Raw Data<br/>BigQuery)]
        STAGED[(Staging<br/>BigQuery)]
        MARTS[(Feature Marts<br/>BigQuery)]
    end

    subgraph Orchestration["Orchestration"]
        SCHED[Cloud Scheduler]
    end

    subgraph Processing["Processing Layer"]
        SIM[Data Simulation<br/>Cloud Run Job<br/>30% Spurious Data]
        DBT[dbt<br/>Cloud Run Job<br/>+ Integrity Tests]
        TRAIN[Model Training<br/>+ Evidently<br/>Cloud Run Job]
    end

    subgraph Serving["Serving Layer"]
        API[Prediction API<br/>Cloud Run Service]
    end

    subgraph Storage["Storage Layer"]
        GCS_MODELS[(Models + Reports<br/>GCS)]
    end

    SCHED -->|Daily| SIM
    SCHED -->|Daily| DBT
    DBT -->|Integrity Failure<br/>or Drift| TRAIN

    SIM --> RAW
    RAW --> DBT
    DBT --> STAGED
    DBT --> MARTS
    MARTS --> TRAIN
    TRAIN -->|MLflow| GCS_MODELS
    GCS_MODELS --> API
```

### Technology Stack

| Component | Technology | Justification |
|-----------|------------|---------------|
| Data Warehouse | BigQuery | Serverless, dbt integration |
| Feature Engineering | dbt | SQL-based, version controlled |
| Model Training | CatBoost | Handles categorical features, proven accuracy |
| Model Registry | GCS + JSON metadata | Simple, cost-effective for MVP |
| Experiment Tracking | MLflow (local dev) | Industry standard, free |
| API Framework | FastAPI | Async, auto-docs, type hints |
| Monitoring | EvidentlyAI | Drift detection, HTML reports |
| Orchestration | Cloud Scheduler + Cloud Run Jobs | Serverless, scale-to-zero |
| IaC | Terraform | GCP-native, declarative |
| CI/CD | GitHub Actions + Cloud Build | Dual platform coverage |

---

## 4. Architecture

### System Context Diagram

```mermaid
C4Context
    title System Context Diagram

    Person(consumer, "API Consumer", "Developers, systems consuming predictions")
    Person(mle, "ML Engineer", "Trains models, monitors performance")
    Person(de, "Data Engineer", "Manages data pipelines")

    System(mlsystem, "ML Prediction System", "Predicts customer group profitability")

    System_Ext(bigquery, "BigQuery", "Data warehouse")
    System_Ext(gcs, "Cloud Storage", "Model and report storage")

    Rel(consumer, mlsystem, "POST /predict")
    Rel(mle, mlsystem, "Monitors, retrains")
    Rel(de, mlsystem, "Manages pipelines")
    Rel(mlsystem, bigquery, "Reads features")
    Rel(mlsystem, gcs, "Stores models")
```

### Container Diagram

```mermaid
flowchart LR
    subgraph GCP["Google Cloud Platform"]
        subgraph CloudRun["Cloud Run"]
            API["API Service<br/>FastAPI"]
            TRAIN_JOB["Training Job<br/>+ Evidently"]
            DBT_JOB["dbt Job<br/>+ Integrity Tests"]
            SIM_JOB["Data Sim Job"]
        end

        subgraph Data["Data Services"]
            BQ[(BigQuery)]
            GCS[(Cloud Storage)]
            SM[Secret Manager]
        end

        subgraph Orchestration["Orchestration"]
            CS[Cloud Scheduler]
        end

        AR[Artifact Registry]
        CB[Cloud Build]
    end

    CS -->|Daily| SIM_JOB
    CS -->|Daily| DBT_JOB
    DBT_JOB -->|Integrity Fail/Drift| TRAIN_JOB

    API --> GCS
    TRAIN_JOB -->|MLflow| GCS
    DBT_JOB --> BQ
    SIM_JOB --> BQ

    CB --> AR
    AR --> CloudRun
```

### Deployment Diagram

```mermaid
flowchart TB
    subgraph GitHub["GitHub"]
        REPO[Repository]
        GHA[GitHub Actions]
    end

    subgraph GCP["GCP europe-west3"]
        subgraph CloudBuild["Cloud Build"]
            BUILD[Build Pipeline]
        end

        subgraph ArtifactRegistry["Artifact Registry"]
            IMG_API[api:latest]
            IMG_ML[ml:latest]
            IMG_DATA[data:latest]
        end

        subgraph CloudRunServices["Cloud Run Services"]
            API_BLUE[API Blue]
            API_GREEN[API Green]
        end

        subgraph CloudRunJobs["Cloud Run Jobs"]
            JOB_TRAIN[training-job<br/>+ evidently]
            JOB_DBT[dbt-job]
            JOB_SIM[data-sim-job]
        end
    end

    REPO -->|Push| GHA
    GHA -->|Trigger| BUILD
    BUILD --> IMG_API
    BUILD --> IMG_ML
    BUILD --> IMG_DATA
    IMG_API --> API_BLUE
    IMG_API --> API_GREEN
    IMG_ML --> JOB_TRAIN
    IMG_DATA --> JOB_DBT
    IMG_DATA --> JOB_SIM
```

---

## 5. Technical Specifications

### Python Dependencies

#### Production

```txt
# Core ML & Data
catboost>=1.2
scikit-learn>=1.4
pandas>=2.2
numpy>=1.26
mlflow>=2.10

# API & Serving
fastapi>=0.109
uvicorn[standard]>=0.27
pydantic>=2.6
pydantic-settings>=2.1

# GCP Integration
google-cloud-bigquery>=3.17
google-cloud-storage>=2.14
google-cloud-secret-manager>=2.18
db-dtypes>=1.2

# Feature Engineering
dbt-core>=1.7
dbt-bigquery>=1.7

# Monitoring
evidently>=0.4

# Logging
loguru>=0.7
rich>=13.7
```

#### Development Only

```txt
# Local experiment tracking
skimpy>=0.0.14
jupyter>=1.0
ipykernel>=6.29

# Testing
pytest>=8.0
pytest-cov>=4.1
pytest-asyncio>=0.23
httpx>=0.26

# Code Quality
ruff>=0.2
mypy>=1.8
radon>=6.0
bandit>=1.7
```

### GCP Resources

| Resource Type | Name | Purpose |
|--------------|------|---------|
| **Cloud Run Service** | `api-serving` | Prediction API |
| **Cloud Run Job** | `model-training` | CatBoost training + Evidently monitoring |
| **Cloud Run Job** | `data-simulation` | Synthetic data generation (30% spurious) |
| **Cloud Run Job** | `dbt-run` | Feature engineering + integrity tests |
| **GCS Bucket** | `{project}-models` | Model artifacts + metadata + Evidently reports |
| **BigQuery Dataset** | `raw` | Raw ingested data (with `is_spurious` flag) |
| **BigQuery Dataset** | `staging` | dbt staging models |
| **BigQuery Dataset** | `marts` | dbt materialized views (features + targets) |
| **Cloud Scheduler** | `daily-data-load` | Triggers data simulation |
| **Cloud Scheduler** | `daily-dbt-run` | Triggers dbt + integrity tests (may trigger retrain) |
| **Artifact Registry** | `ml-images` | Docker image storage |
| **Secret Manager** | `api-keys` | API authentication secrets |
| **Service Account** | `api-runner` | API service identity |
| **Service Account** | `training-runner` | Training job identity |
| **Service Account** | `scheduler-invoker` | Scheduler identity |

### Dockerfiles

| File | Base Image | Target(s) | Size (est.) |
|------|------------|-----------|-------------|
| `dockerfiles/api.Dockerfile` | `python:3.13-slim` | API serving | ~250MB |
| `dockerfiles/ml.Dockerfile` | `python:3.13-slim` | `training` (includes Evidently) | ~550MB |
| `dockerfiles/data.Dockerfile` | `python:3.13-slim` | `data-sim`, `dbt` | ~220MB |

---

## 6. Infrastructure

### Terraform Structure

```
terraform/
├── main.tf              # Provider, project setup
├── storage.tf           # GCS buckets
├── bigquery.tf          # Datasets
├── cloud_run.tf         # Services + Jobs
├── scheduler.tf         # Cloud Scheduler jobs
├── iam.tf               # Service accounts, roles
├── secrets.tf           # Secret Manager
├── variables.tf         # Input variables
├── outputs.tf           # Output values
├── versions.tf          # Provider versions
├── dev.tfvars           # Development environment
└── prod.tfvars          # Production environment
```

### Region Comparison

| Factor | europe-west3 (Frankfurt) | us-central1 (Iowa) |
|--------|-------------------------|-------------------|
| **Cloud Run (CPU)** | $0.000024/vCPU-sec | $0.000024/vCPU-sec |
| **Cloud Run (Memory)** | $0.0000025/GiB-sec | $0.0000025/GiB-sec |
| **BigQuery (Storage)** | $0.02/GB/mo | $0.02/GB/mo |
| **BigQuery (Query)** | $6.25/TB | $6.25/TB |
| **GCS (Storage)** | $0.023/GB/mo | $0.020/GB/mo |
| **GCS (Egress to EU)** | Free | $0.12/GB |
| **Latency to EU users** | ~10-20ms | ~100-150ms |
| **Carbon footprint** | Low | Medium |

**Decision:** `europe-west3` — minimal cost difference, better EU latency.

### Secret Manager

| Secret | Purpose | Rotation |
|--------|---------|----------|
| `api-key-primary` | API authentication | Manual |
| `gcp-sa-key` | Service account credentials | 90 days |

**Implementation effort:** +1-2 hours over environment variables.

---

## 7. API Specification

### Endpoints

| Method | Path | Purpose | Auth |
|--------|------|---------|------|
| `POST` | `/predict` | Production prediction | API Key |
| `GET` | `/predict/demo` | Demo prediction (random sample) | None |
| `GET` | `/examples` | Sample input payloads | None |
| `GET` | `/health` | Health check | None |
| `GET` | `/docs` | Swagger UI | None |
| `GET` | `/model/info` | Current model metadata | None |

### Request/Response Schemas

#### POST /predict

**Request:**
```json
{
  "g1_1": 45.2, "g1_2": 12.8, "g1_3": -3.1, "...": "...",
  "g2_1": 38.1, "g2_2": 15.3, "g2_3": -1.8, "...": "...",
  "c_1": 7.1, "c_2": -2.5, "c_3": 1.3, "...": "..."
}
```

**Response:**
```json
{
  "prediction": 1,
  "probabilities": {
    "0": 0.12,
    "1": 0.67,
    "2": 0.21
  },
  "interpretation": "Group 1 predicted most profitable",
  "expected_profit": 54.50,
  "model_version": "v1.2.0",
  "timestamp": "2026-01-07T14:30:00Z"
}
```

#### GET /predict/demo

**Response:**
```json
{
  "input_sample": {"g1_1": 45.2, "...": "..."},
  "prediction": 1,
  "probabilities": {"0": 0.12, "1": 0.67, "2": 0.21},
  "interpretation": "Group 1 predicted most profitable",
  "expected_profit": 54.50,
  "model_version": "v1.2.0"
}
```

### Authentication Options

| Option | Monthly Cost | Effort | Security Level |
|--------|-------------|--------|----------------|
| **API Key (header)** | $0.06 | 2-3 hrs | Medium |
| **OAuth 2.0 (GCP IAM)** | $0 | 6-8 hrs | High |
| **Open (no auth)** | $0 | 0 hrs | None |

**Decision:** API Key for MVP — balance of security and simplicity.

---

## 8. Data Pipeline

### Data Flow

```mermaid
flowchart TB
    subgraph Ingestion["Ingestion (Daily)"]
        SIM[Data Simulation Job<br/>30% Spurious Data]
    end

    subgraph Warehouse["BigQuery"]
        RAW[(raw.customer_groups<br/>+ is_spurious flag)]
        STG[(staging.stg_*)]
        MART_F[(marts.mart_features<br/>Materialized View)]
        MART_T[(marts.mart_targets<br/>Materialized View)]
    end

    subgraph Transform["dbt + Integrity Tests"]
        DBT_STG[Staging Models]
        DBT_MART[Mart Models]
        DBT_TEST[Integrity Tests]
    end

    subgraph Actions["Test Results"]
        IMPUTE[Impute/Flag<br/>Rows]
        ALERT[Raise Alert]
        RETRAIN[Trigger Retrain]
    end

    SIM -->|INSERT| RAW
    RAW --> DBT_STG
    DBT_STG --> STG
    STG --> DBT_MART
    DBT_MART --> MART_F
    DBT_MART --> MART_T
    DBT_MART --> DBT_TEST

    DBT_TEST -->|null/unique fail| IMPUTE
    DBT_TEST -->|null/unique fail| ALERT
    DBT_TEST -->|min/max or drift fail| RETRAIN
    DBT_TEST -->|min/max or drift fail| ALERT
    IMPUTE --> MART_F
```

### dbt Models

| Layer | Model | Type | Description |
|-------|-------|------|-------------|
| **Staging** | `stg_customer_groups` | View | Clean, typed raw data |
| **Staging** | `stg_features_continuous` | View | Continuous feature casting |
| **Staging** | `stg_features_categorical` | View | Categorical feature encoding |
| **Marts** | `mart_features` | **Materialized View** | Pre-campaign features (PK: `comparison_id`) |
| **Marts** | `mart_targets` | **Materialized View** | Post-campaign targets (PK: `comparison_id`) |
| **Marts** | `dim_feature_metadata` | Table | Feature statistics for validation |

### Training Data Join

Features and targets are joined in the training job on primary key:

```sql
SELECT
    f.*,
    t.target,
    CURRENT_TIMESTAMP() as run_timestamp
FROM `marts.mart_features` f
JOIN `marts.mart_targets` t USING (comparison_id)
WHERE f.row_modified IS NULL  -- Exclude flagged rows from training
```

### dbt Integrity Tests

| Test Type | Columns | On Failure | Trigger Retrain? |
|-----------|---------|------------|------------------|
| `unique` | `comparison_id` | Remove duplicate, flag row, alert | No |
| `not_null` | All required fields | Impute median, flag row, alert | No |
| `accepted_values` | `target` (0, 1, 2) | Alert | No |
| `expect_column_values_to_be_between` | All features | **Alert + Retrain** | **Yes** |
| `dbt_expectations.expect_column_kl_divergence_to_be_less_than` | Distribution drift | **Alert + Retrain** | **Yes** |

### Row Flagging Schema

| Column | Table | Type | Description |
|--------|-------|------|-------------|
| `is_spurious` | `raw.customer_groups` | BOOLEAN | Injected by simulation job |
| `row_modified` | `marts.mart_features` | BOOLEAN | Row was imputed or deduped |
| `modification_type` | `marts.mart_features` | STRING | `imputed`, `deduped`, or NULL |
| `run_timestamp` | `marts.mart_features` | TIMESTAMP | dbt run time |

### Data Simulation

The data simulation job generates synthetic customer comparison records based on statistical distributions from `customerGroups.csv`:

- **Daily batch:** 50-100 new records
- **Spurious data injection:** 30% chance per record
- **Spurious data types:**
  - Out-of-range values (e.g., `g1_1 = 99999`)
  - Null/missing values
  - Wrong data types
  - Subtle distribution drift
- **Flagging:** `is_spurious = TRUE` for injected bad data
- **Purpose:** Test data integrity pipeline and trigger observable retraining within ~1 week

---

## 9. ML Pipeline

### Training Pipeline

```mermaid
flowchart TB
    TRIGGER[dbt Integrity Test<br/>or Drift Detection] --> FETCH[Fetch Features + Targets<br/>from BigQuery marts]
    FETCH --> SPLIT[Train/Test Split]
    SPLIT --> TRAIN[Train CatBoost]
    TRAIN --> EVAL[Evaluate Metrics]

    subgraph Evidently["EvidentlyAI (in Training Job)"]
        DATA_DRIFT[Data Drift Report<br/>vs Previous Training Set]
        MODEL_COMP[Model Comparison<br/>New vs Current]
        PERF_REPORT[Performance Metrics<br/>Report]
    end

    EVAL --> DATA_DRIFT
    EVAL --> MODEL_COMP
    EVAL --> PERF_REPORT

    MODEL_COMP --> CHECK{New Model<br/>Better?}
    CHECK -->|Yes| LOG[Log to MLflow<br/>Upload to GCS]
    CHECK -->|No| ALERT[Alert: Model Degradation<br/>Keep Current Model]

    LOG --> REGISTER[Update Model Registry<br/>JSON Metadata]
    REGISTER --> SAVE_REPORTS[Save Evidently Reports<br/>to GCS]

    ALERT --> SAVE_REPORTS
```

### Model Registry (GCS-based)

**Structure:**
```
gs://{project}-models/
├── models/
│   ├── v1.0.0/
│   │   ├── model.cbm
│   │   └── metadata.json
│   ├── v1.1.0/
│   │   ├── model.cbm
│   │   └── metadata.json
│   └── latest -> v1.1.0
└── registry.json
```

**metadata.json:**
```json
{
  "version": "v1.1.0",
  "created_at": "2026-01-07T10:00:00Z",
  "metrics": {
    "accuracy": 0.592,
    "profit_lift": 6.32,
    "profitable_targeting_accuracy": 0.772
  },
  "features": ["g1_1", "g1_2", "..."],
  "categorical_features": ["c_5", "c_6", "c_7", "c_8", "c_24"],
  "training_rows": 5296,
  "mlflow_run_id": "abc123"
}
```

### Local Development with MLflow

```yaml
# docker-compose.yml (excerpt)
services:
  mlflow:
    image: python:3.13-slim
    ports:
      - "5000:5000"
    volumes:
      - ./mlruns:/mlruns
      - ./models:/models
    command: >
      sh -c "pip install mlflow && mlflow ui --host 0.0.0.0 --backend-store-uri /mlruns"
```

Access MLflow UI at `http://localhost:5000` during local development.

### Vertex AI Integration (Future)

Training module includes abstract registry interface for future Vertex AI migration:

```python
class ModelRegistry(ABC):
    def log_model(self, model, metrics, params): ...
    def load_model(self, version): ...

class GCSModelRegistry(ModelRegistry): ...      # Production (current)
class MLflowModelRegistry(ModelRegistry): ...   # Local development
class VertexAIModelRegistry(ModelRegistry): ... # Future implementation
```

---

## 10. Monitoring

### EvidentlyAI Integration

EvidentlyAI runs **within the training job** (not as a separate scheduled job). This simplifies infrastructure while providing comprehensive monitoring during retraining.

| Report | Trigger | Purpose |
|--------|---------|---------|
| Data Drift | On retrain | Compare new training data vs previous reference set |
| Model Comparison | On retrain | Compare new model metrics vs current production model |
| Performance Metrics | On retrain | Log accuracy, profit lift, targeting accuracy |

### Report Storage

```
gs://{project}-models/
├── models/
│   ├── v1.0.0/
│   │   └── model.cbm
│   └── v1.1.0/
│       └── model.cbm
├── reports/
│   ├── v1.0.0/
│   │   ├── data_drift_report.html
│   │   ├── model_comparison_report.html
│   │   └── performance_report.html
│   └── v1.1.0/
│       ├── data_drift_report.html
│       ├── model_comparison_report.html
│       └── performance_report.html
├── reference/
│   └── training_reference.parquet   # Previous training set for drift comparison
└── registry.json
```

### Monitoring Flow

```mermaid
flowchart TB
    subgraph Triggers["Retrain Triggers"]
        DBT[dbt Integrity Test<br/>min/max or drift failure]
    end

    subgraph Training["Training Job"]
        TRAIN[Train New Model]
        EVIDENTLY[EvidentlyAI Reports]
        COMPARE{New Model<br/>Better?}
    end

    subgraph Outcomes["Outcomes"]
        DEPLOY[Deploy New Model]
        KEEP[Keep Current Model]
        ALERT[Alert: Degradation]
    end

    DBT --> TRAIN
    TRAIN --> EVIDENTLY
    EVIDENTLY --> COMPARE
    COMPARE -->|Yes| DEPLOY
    COMPARE -->|No| KEEP
    COMPARE -->|No| ALERT
```

### Model Comparison Criteria

| Metric | Threshold | Action if Worse |
|--------|-----------|-----------------|
| Accuracy | < current - 2% | Alert, keep current model |
| Profit Lift | < current - 5% | Alert, keep current model |
| Profitable Targeting Accuracy | < current - 3% | Alert, keep current model |

### Reference Dataset Management

- **Initial reference:** Full training set from first model deployment
- **Updates:** Reference updated only when new model is deployed
- **Storage:** Parquet format in GCS for efficient comparison

### Alerting

- **Mechanism:** Cloud Logging + Log-based alerts
- **Alert conditions:**
  - New model performs worse than current
  - Data drift detected above threshold
  - dbt integrity test failures
- **Notification:** Email via Cloud Monitoring (future: Slack webhook)

---

## 11. Testing

### Test Structure

```
tests/
├── unit/
│   ├── test_features.py       # dbt logic, transformations
│   ├── test_training.py       # Model training, registry
│   ├── test_serving.py        # API endpoints, validation
│   ├── test_monitoring.py     # Drift detection, reports
│   └── test_data_sim.py       # Synthetic data generation
├── integration/
│   ├── test_api_model.py      # API → Model → Response
│   ├── test_training_registry.py  # Training → GCS
│   └── test_dbt_bigquery.py   # dbt → BigQuery
├── fixtures/
│   ├── sample_input.json      # 100 sampled rows
│   └── sample_model.cbm       # Pre-trained test model
└── conftest.py                # Shared fixtures, mocks
```

### Test Specifications

| Module | Coverage | Mock Dependencies |
|--------|----------|-------------------|
| `src/features/` | dbt SQL logic, transformations | BigQuery client |
| `src/training/` | Model training, registry upload | GCS, MLflow |
| `src/serving/` | API endpoints, input validation | Model file, GCS |
| `src/monitoring/` | Drift detection, report generation | GCS, BigQuery |
| `src/data_sim/` | Synthetic data generation | BigQuery client |

### Quality Gates

| Check | Tool | Threshold |
|-------|------|-----------|
| Coverage | pytest-cov | 95% target (not blocking) |
| Linting | ruff | Zero errors |
| Type checking | mypy | Zero errors |
| Security | bandit | Zero high-severity |
| Complexity | radon | CC ≤ 10 per function |

### Test Data Strategy

| Type | Source | Usage |
|------|--------|-------|
| Fixtures | Sampled from `customerGroups.csv` (100 rows) | Unit tests |
| Integration | Sampled from `customerGroups.csv` (500 rows) | Integration tests |
| Full dataset | `data/processed/` splits | Local dev |

### Docker Compose Testing

```bash
# Run full integration test suite
docker compose --profile test up --abort-on-container-exit

# Local development with emulators
docker compose up api mlflow gcs-emulator bigquery-emulator
```

---

## 12. CI/CD

### Pipeline Overview

```mermaid
flowchart LR
    subgraph PR["Pull Request"]
        LINT[Ruff + MyPy]
        SEC[Bandit]
        TEST[Pytest]
        RAD[Radon]
    end

    subgraph Merge["Merge to Main"]
        BUILD[Cloud Build]
        PUSH[Push Images]
        DEPLOY[Deploy Blue/Green]
        SMOKE[Smoke Tests]
    end

    PR --> Merge
```

### GitHub Actions Workflows

| Workflow | Trigger | Jobs |
|----------|---------|------|
| `pre-commit.yml` | PR opened/updated | ruff, mypy, bandit, radon |
| `test.yml` | PR opened/updated | pytest with coverage |
| `deploy.yml` | Push to main | Cloud Build trigger |

### Pre-commit Checks

```yaml
# .github/workflows/pre-commit.yml
jobs:
  lint:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.13'
      - run: pip install ruff mypy bandit radon
      - run: ruff check .
      - run: mypy src/
      - run: bandit -r src/
      - run: radon cc src/ -a -nc

  docs:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: '3.13'
      - run: pip install radon dbt-core dbt-bigquery
      # Generate radon metrics
      - run: radon cc src/ -j > docs/code_metrics/radon_cc.json
      - run: radon mi src/ -j > docs/code_metrics/radon_mi.json
      - run: radon raw src/ -j > docs/code_metrics/radon_raw.json
      # Generate dbt docs (requires BQ connection or --no-compile)
      - run: cd dbt && dbt docs generate --no-compile
      - run: cp -r dbt/target/generated_docs docs/dbt/
```

### Cloud Build Configuration

```yaml
# cloudbuild.yaml
steps:
  # Build images
  - name: 'gcr.io/cloud-builders/docker'
    args: ['build', '-t', 'gcr.io/$PROJECT_ID/api', '-f', 'dockerfiles/api.Dockerfile', '.']

  # Push to Artifact Registry
  - name: 'gcr.io/cloud-builders/docker'
    args: ['push', 'gcr.io/$PROJECT_ID/api']

  # Deploy with blue/green
  - name: 'gcr.io/google.com/cloudsdktool/cloud-sdk'
    args:
      - 'run'
      - 'deploy'
      - 'api-serving'
      - '--image=gcr.io/$PROJECT_ID/api'
      - '--region=europe-west3'
      - '--tag=green'
      - '--no-traffic'

  # Smoke test
  - name: 'gcr.io/cloud-builders/curl'
    args: ['-f', 'https://api-serving-green-xxx.run.app/health']

  # Shift traffic
  - name: 'gcr.io/google.com/cloudsdktool/cloud-sdk'
    args:
      - 'run'
      - 'services'
      - 'update-traffic'
      - 'api-serving'
      - '--to-tags=green=100'
```

### Blue/Green Deployment

| Phase | Traffic Split | Rollback Time |
|-------|--------------|---------------|
| Deploy green (no traffic) | blue: 100%, green: 0% | N/A |
| Smoke test green | blue: 100%, green: 0% | N/A |
| Shift traffic | blue: 0%, green: 100% | <1 minute |
| Rollback (if needed) | blue: 100%, green: 0% | <1 minute |

---

## 13. Cost Analysis

### Monthly Cost Estimate

| Component | Usage | Cost |
|-----------|-------|------|
| **Cloud Run - API** | Scale-to-zero, ~1000 requests/mo | $1-3 |
| **Cloud Run Jobs** | 3 jobs (training+evidently, data-sim, dbt), ~30 executions/mo | $2-4 |
| **BigQuery** | <1GB storage, <10GB queries | $0-1 |
| **GCS** | ~2GB storage (models + reports) | $0.05 |
| **Cloud Scheduler** | 2 jobs (daily data + dbt) | $0.06 |
| **Artifact Registry** | ~1GB images | $0.10 |
| **Secret Manager** | 2 secrets, ~100 accesses | $0.06 |
| **Cloud Build** | Free tier (120 min/day) | $0 |
| **Total** | | **$4-9/mo** |

### Cost vs Budget

| Scenario | Estimated Cost | Within Budget |
|----------|---------------|---------------|
| Minimal usage (demo) | $4-6/mo | ✓ |
| Moderate usage | $8-15/mo | ✓ |
| Heavy usage | $15-25/mo | ✓ |
| With Cloud SQL (MLflow) | $25-40/mo | ✗ |

**Budget buffer:** $15-25/mo available for unexpected usage or enhancements.

---

## 14. User Stories

### Data Engineer

| ID | Story | Acceptance Criteria |
|----|-------|---------------------|
| DE-1 | As a DE, I want scheduled data loads so new customer data flows into BigQuery daily | Cloud Scheduler triggers daily, data appears in BigQuery |
| DE-2 | As a DE, I want dbt to transform raw data into features so models use consistent inputs | dbt run completes, mart tables populated |
| DE-3 | As a DE, I want data validation so bad data doesn't corrupt the pipeline | Evidently checks run, alerts on anomalies |

### ML Engineer

| ID | Story | Acceptance Criteria |
|----|-------|---------------------|
| ML-1 | As an MLE, I want automated retraining when drift is detected so model stays accurate | Drift alert → training job triggers → new model registered |
| ML-2 | As an MLE, I want model versioning so I can rollback if needed | Models in GCS with version metadata, rollback documented |
| ML-3 | As an MLE, I want experiment tracking locally so I can compare runs | MLflow UI shows metrics, params, artifacts |
| ML-4 | As an MLE, I want model performance metrics logged so I can monitor degradation | Accuracy, profit lift logged per training run |

### API Consumer

| ID | Story | Acceptance Criteria |
|----|-------|---------------------|
| API-1 | As a consumer, I want to submit customer data and get predictions | POST `/predict` returns prediction + probabilities |
| API-2 | As a consumer, I want example inputs so I can test the API easily | GET `/examples` returns valid sample payloads |
| API-3 | As a consumer, I want a demo endpoint so I can see the API work without crafting input | GET `/predict/demo` returns prediction on random sample |
| API-4 | As a consumer, I want interactive docs so I can explore the API | Swagger UI at `/docs` |

### DevOps

| ID | Story | Acceptance Criteria |
|----|-------|---------------------|
| DO-1 | As DevOps, I want IaC so infrastructure is reproducible | `terraform apply` creates all GCP resources |
| DO-2 | As DevOps, I want CI checks on PR so bad code doesn't merge | GitHub Actions runs ruff, mypy, pytest, bandit |
| DO-3 | As DevOps, I want CD on main so deployments are automatic | Merge to main → Cloud Build → Cloud Run updated |
| DO-4 | As DevOps, I want blue/green deploys so rollbacks are instant | Traffic splitting configured, rollback < 1 min |

### Stakeholder

| ID | Story | Acceptance Criteria |
|----|-------|---------------------|
| SH-1 | As a stakeholder, I want to see profit lift metrics so I understand business value | API response includes expected profit |
| SH-2 | As a stakeholder, I want monitoring reports so I know the system is healthy | HTML reports in GCS, viewable via link |

---

## 15. Project Structure

```
project-root/
├── .github/
│   └── workflows/
│       ├── pre-commit.yml
│       ├── test.yml
│       └── deploy.yml
│
├── data/
│   ├── raw/
│   │   └── customerGroups.csv
│   ├── processed/
│   │   ├── pre_campaign_features.csv
│   │   └── post_campaign_targets.csv
│   └── fixtures/
│       └── sample_100.csv
│
├── dbt/
│   ├── dbt_project.yml
│   ├── profiles.yml
│   ├── packages.yml              # dbt_expectations package
│   ├── models/
│   │   ├── staging/
│   │   │   ├── stg_customer_groups.sql
│   │   │   └── schema.yml
│   │   └── marts/
│   │       ├── mart_features.sql     # Materialized view
│   │       ├── mart_targets.sql      # Materialized view
│   │       └── schema.yml            # Integrity tests
│   └── target/
│       └── generated_docs/       # dbt docs generate output
│
├── dockerfiles/
│   ├── api.Dockerfile
│   ├── ml.Dockerfile
│   └── data.Dockerfile
│
├── docs/
│   ├── PRD.md
│   ├── architecture.md
│   ├── eda_summary.md
│   ├── model_evaluation.md
│   ├── dbt/                      # Symlink or copy from dbt/target/generated_docs
│   │   └── index.html
│   ├── code_metrics/
│   │   ├── radon_cc.json         # Cyclomatic complexity
│   │   ├── radon_mi.json         # Maintainability index
│   │   └── radon_raw.json        # Raw metrics (LOC, SLOC, etc.)
│   └── diagrams/
│       └── *.png
│
├── notebooks/
│   ├── eda.ipynb
│   └── model_tuning.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── serving/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── schemas.py
│   │   └── model_loader.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   └── registry.py
│   ├── features/
│   │   ├── __init__.py
│   │   └── engineering.py
│   ├── monitoring/
│   │   ├── __init__.py
│   │   ├── drift.py
│   │   └── reports.py
│   └── data_sim/
│       ├── __init__.py
│       └── generate.py
│
├── terraform/
│   ├── main.tf
│   ├── storage.tf
│   ├── bigquery.tf
│   ├── cloud_run.tf
│   ├── scheduler.tf
│   ├── iam.tf
│   ├── secrets.tf
│   ├── variables.tf
│   ├── outputs.tf
│   ├── versions.tf
│   ├── dev.tfvars
│   └── prod.tfvars
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── fixtures/
│   └── conftest.py
│
├── .gitignore
├── .pre-commit-config.yaml
├── CLAUDE.md
├── README.md
├── docker-compose.yml
├── cloudbuild.yaml
├── pyproject.toml
└── requirements.txt
```

---

## 16. Future Work

### High Priority

| Item | Effort | Benefit |
|------|--------|---------|
| **EvidentlyAI online monitoring** | 10-14 hrs | Monitor prediction drift, target drift, online data drift in real-time. Requires prediction logging to BigQuery and scheduled drift checks. |
| Add staging environment (dev → staging → prod) | 4-6 hrs | Safer deployments |
| Vertex AI Model Registry integration | 4-6 hrs | GCP-native, better lineage |
| Cloud Run MLflow server | 3-4 hrs | Team experiment tracking UI |
| Cloud Run Evidently dashboard (scale-to-zero) | 3-4 hrs | Live monitoring UI |
| Streamlit UI | 6-10 hrs | Non-technical demo |

### Medium Priority

| Item | Effort | Benefit |
|------|--------|---------|
| **Hyperparameter optimization (Optuna)** | 4-6 hrs | Re-enable if model performance degrades. Tested during development (20 trials) but showed no improvement over defaults — excluded from MVP to simplify production deployment. |
| Modularize Terraform into reusable modules | 6-8 hrs | Maintainability |
| Cloud Monitoring dashboards + alerts | 4-6 hrs | Operational visibility |
| Batch prediction endpoint | 3-4 hrs | Bulk scoring |
| API authentication (OAuth 2.0) | 4-6 hrs | Production security |
| Load testing (Locust) | 4-6 hrs | Performance baselines |
| Prediction logging to BigQuery | 2-3 hrs | Audit trail, enables online monitoring |
| Custom domain + Cloud Load Balancer | 2-3 hrs | Professional URLs |
| A/B testing framework for models | 8-12 hrs | Data-driven model selection |
| Custom distribution tests (PSI, KS) | 6-8 hrs | More sensitive drift detection than threshold-based tests |

### Low Priority

| Item | Effort | Benefit |
|------|--------|---------|
| VPC + private endpoints | 4-6 hrs | Security hardening |
| GPU training support | 2-3 hrs | Faster training |
| Feature store (Vertex AI or Feast) | 12-16 hrs | Feature reuse |
| Vertex AI Endpoint migration | 6-8 hrs | Managed serving |
| Distributed tracing (OpenTelemetry) | 6-8 hrs | Debug latency |
| Model regression tests | 2-3 hrs | Catch degradation |
| Contract testing for API | 3-4 hrs | Consumer compatibility |
| Architecture decision records (ADRs) | 2-3 hrs | Decision history |
| Video walkthrough / demo recording | 2-3 hrs | Onboarding |

---

## 17. Appendix

### A. Feature List

**Pre-campaign features (67 total):**
- `g1_1` to `g1_20`: Group 1 features
- `g2_1` to `g2_20`: Group 2 features
- `c_1` to `c_27`: Comparison features

**Categorical features (5):**
- `c_5`, `c_6`, `c_7`, `c_8`: Binary
- `c_24`: 5 unique values

### B. Business Metrics Formulas

```python
# Profit calculation
CORRECT_TARGET_PAYOFF = 100    # Correctly identify profitable group
WRONG_TARGET_PAYOFF = -50      # Target wrong group (still some value)
NEITHER_TARGETED_PAYOFF = -100 # Target when neither profitable

# Profit lift
profit_lift = (model_profit - baseline_profit) / abs(baseline_profit)

# Profitable targeting accuracy
profitable_accuracy = correct_targets / total_profitable_campaigns
```

### C. Model Performance Summary

| Metric | Value |
|--------|-------|
| Accuracy | 59.2% |
| Profit Lift | 632% |
| Profitable Targeting Accuracy | 77.2% |
| Value Capture Rate | 98.4% |

### D. Reference Links

- [CatBoost Documentation](https://catboost.ai/docs/)
- [dbt Documentation](https://docs.getdbt.com/)
- [EvidentlyAI Documentation](https://docs.evidentlyai.com/)
- [Cloud Run Documentation](https://cloud.google.com/run/docs)
- [Terraform GCP Provider](https://registry.terraform.io/providers/hashicorp/google/latest/docs)

---

## Approval

| Role | Name | Date | Signature |
|------|------|------|-----------|
| Product Owner | | | |
| Tech Lead | | | |
| ML Engineer | | | |
| DevOps | | | |

---

*Document generated: 2026-01-07*
