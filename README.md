# Customer Profitability Prediction Pipeline

A production ML pipeline for predicting which customer group will be most profitable after a marketing campaign. Built on GCP with scale-to-zero architecture optimized for cost (<$30/month).

## Overview

This project implements a complete ML pipeline including:

- **Data Layer**: dbt for feature engineering with BigQuery
- **Training**: CatBoost classifier with profit-aware evaluation
- **Serving**: FastAPI with public REST API
- **Monitoring**: EvidentlyAI for data drift detection
- **Infrastructure**: Terraform for GCP resources
- **CI/CD**: GitHub Actions with blue/green deployment

### Key Metrics

| Metric | Value |
|--------|-------|
| Accuracy | ~59% |
| Profit Lift | 632% over baseline |
| Targeting Accuracy | 77% on profitable campaigns |

## Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Data Sim Job   │───▶│   BigQuery      │◀───│   dbt Models    │
│  (Cloud Run)    │    │   (raw/marts)   │    │   (staging)     │
└─────────────────┘    └────────┬────────┘    └─────────────────┘
                                │
                                ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  Training Job   │───▶│   GCS Registry  │───▶│   FastAPI       │
│  (Cloud Run)    │    │   (models)      │    │   (Cloud Run)   │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │
         ▼
┌─────────────────┐
│  EvidentlyAI    │
│  (drift reports)│
└─────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- GCP account (for deployment)
- Terraform 1.5+ (for infrastructure)

### Local Development

```bash
# Clone repository
git clone <repo-url>
cd code-challenge

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/unit -v

# Start local services
docker-compose up -d

# API available at http://localhost:8000
```

### Run Training Locally

```bash
# Generate synthetic data and train model
python -m src.training.main --use-local-data --skip-registry

# With MLflow tracking
python -m src.training.main --use-local-data --skip-registry --mlflow-tracking
```

## Project Structure

```
├── src/
│   ├── common/          # Shared schemas, constants, exceptions
│   ├── data_sim/        # Data simulation for spurious data
│   ├── monitoring/      # EvidentlyAI drift detection
│   ├── serving/         # FastAPI application
│   └── training/        # CatBoost training pipeline
├── dbt/
│   └── models/          # dbt staging and mart models
├── terraform/           # GCP infrastructure
├── dockerfiles/         # Docker images
├── tests/               # Unit and integration tests
└── docs/                # Documentation
```

## API Endpoints

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/predict` | POST | API Key | Make prediction |
| `/predict/demo` | GET | None | Demo with random data |
| `/predict/batch` | POST | API Key | Batch predictions |
| `/health` | GET | None | Health check |
| `/examples` | GET | None | Example payloads |
| `/model/info` | GET | None | Model metadata |
| `/docs` | GET | None | Swagger UI |

### Example Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-api-key" \
  -d '{
    "g1_1": 4.5, "g1_2": 1.0, ...
  }'
```

### Example Response

```json
{
  "prediction": 1,
  "probabilities": {"0": 0.2, "1": 0.6, "2": 0.2},
  "interpretation": "Group 1 is predicted to be most profitable (60.0% confidence).",
  "expected_profit": 50.0,
  "model_version": "v20240101120000"
}
```

## Deployment

### Infrastructure Setup

```bash
cd terraform

# Initialize Terraform
terraform init

# Plan changes (dev environment)
terraform plan -var-file=dev.tfvars

# Apply changes
terraform apply -var-file=dev.tfvars
```

### Build and Push Images

```bash
# Set project
export PROJECT_ID=your-project-id
export REGION=europe-west3

# Authenticate
gcloud auth configure-docker ${REGION}-docker.pkg.dev

# Build and push
docker build -t ${REGION}-docker.pkg.dev/${PROJECT_ID}/customer-profitability/api:latest -f dockerfiles/api.Dockerfile .
docker push ${REGION}-docker.pkg.dev/${PROJECT_ID}/customer-profitability/api:latest
```

### Deploy to Cloud Run

```bash
gcloud run deploy customer-profitability-api \
  --image=${REGION}-docker.pkg.dev/${PROJECT_ID}/customer-profitability/api:latest \
  --region=${REGION} \
  --allow-unauthenticated
```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `GCP_PROJECT` | GCP project ID | Required |
| `GCP_REGION` | GCP region | europe-west3 |
| `ENVIRONMENT` | Environment name | dev |
| `API_KEY` | API authentication key | None |
| `BIGQUERY_DATASET` | BigQuery dataset | marts |

## Development

### Code Quality

```bash
# Format code
ruff format .

# Lint code
ruff check . --fix

# Type check
mypy src/

# Security scan
bandit -r src/ -ll

# Run all pre-commit hooks
pre-commit run --all-files
```

### Testing

```bash
# Unit tests
pytest tests/unit -v

# Integration tests
pytest tests/integration -v

# With coverage
pytest tests/ -v --cov=src --cov-report=html
```

### dbt

```bash
cd dbt

# Install packages
dbt deps

# Run models
dbt run

# Run tests
dbt test
```

## Model Details

### Features

- **67 pre-campaign features**:
  - `g1_1` to `g1_20`: Group 1 features
  - `g2_1` to `g2_20`: Group 2 features
  - `c_1` to `c_27`: Comparison features

- **Categorical features**: `c_5`, `c_6`, `c_7`, `c_8`, `c_24`

### Target Classes

| Class | Label | Description |
|-------|-------|-------------|
| 0 | neither | Neither group profitable |
| 1 | group_1 | Group 1 most profitable |
| 2 | group_2 | Group 2 most profitable |

### Profit Payoffs

| Scenario | Profit |
|----------|--------|
| Correct target | +$100 |
| Wrong target | -$50 |
| Neither targeted | -$100 |
| Neither skipped | $0 |

## License

MIT License - See [LICENSE](LICENSE) for details.
