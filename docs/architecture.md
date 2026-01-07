# Architecture Documentation

## System Architecture

The Customer Profitability Prediction Pipeline is a serverless ML system built on Google Cloud Platform with a focus on cost efficiency (<$30/month) and operational simplicity.

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Cloud Scheduler                                 │
│                     (Daily data sim, Weekly training)                       │
└────────────────────────────┬───────────────────────────────────────────────┘
                             │ Triggers
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Cloud Run Jobs                                     │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐          │
│  │   Data Sim Job   │  │  Training Job    │  │   dbt Job        │          │
│  │  (30% spurious)  │  │  (CatBoost +     │  │  (BigQuery       │          │
│  │                  │  │   Evidently)     │  │   transforms)    │          │
│  └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘          │
└───────────┼─────────────────────┼─────────────────────┼─────────────────────┘
            │                     │                     │
            ▼                     ▼                     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                              BigQuery                                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                     │
│  │     raw      │─▶│   staging    │─▶│    marts     │                     │
│  │  (ingested)  │  │   (cleaned)  │  │  (features)  │                     │
│  └──────────────┘  └──────────────┘  └──────────────┘                     │
└───────────────────────────────────────────────────────────────────────────┘
            ▲                     │
            │                     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                           Cloud Storage                                    │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                     │
│  │    models/   │  │   reports/   │  │  reference/  │                     │
│  │  (registry)  │  │  (Evidently) │  │   (drift)    │                     │
│  └──────────────┘  └──────────────┘  └──────────────┘                     │
└───────────────────────────────────────────────────────────────────────────┘
                             │
                             ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                           Cloud Run Service                                │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                    FastAPI (Scale-to-Zero)                          │  │
│  │  /predict  /health  /model/info  /docs                              │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────┘
```

## Component Details

### 1. Data Layer

#### BigQuery Datasets

| Dataset | Purpose |
|---------|---------|
| `raw` | Ingested customer group data |
| `staging` | Cleaned data with type casting |
| `marts` | Feature matrices for training |

#### dbt Models

```
models/
├── staging/
│   ├── stg_customer_groups.sql   # Type casting, cleaning
│   └── schema.yml                 # Source definitions
└── marts/
    ├── mart_features.sql          # 67 pre-campaign features
    ├── mart_targets.sql           # Target variable
    └── schema.yml                 # Data quality tests
```

### 2. Training Pipeline

#### Training Job Flow

```
1. Load Data
   └── BigQuery marts → pandas DataFrame

2. Check Drift
   └── Evidently: compare current vs reference

3. Train Model
   └── CatBoost with early stopping

4. Evaluate
   └── Accuracy + Profit metrics

5. Register
   └── GCS with JSON metadata
```

#### Model Registry Structure

```
gs://{project}-models/
├── models/{version}/
│   ├── model.cbm           # Trained model
│   └── metadata.json       # Performance metrics
├── reports/{version}/
│   ├── drift_report.html   # Data drift analysis
│   └── performance.html    # Model performance
├── reference/
│   └── training_reference.parquet
└── registry.json           # Version index
```

### 3. Serving Layer

#### API Architecture

```
FastAPI Application
├── Lifespan
│   └── Load model from GCS on startup
├── Routes
│   ├── /predict          # POST - Authenticated
│   ├── /predict/demo     # GET - Public
│   ├── /predict/batch    # POST - Authenticated
│   ├── /health           # GET - Public
│   ├── /examples         # GET - Public
│   └── /model/*          # GET - Public
└── Exception Handlers
    └── Custom error responses
```

### 4. Monitoring

#### Evidently Integration

- Runs within training job (not separately scheduled)
- Generates HTML reports stored in GCS
- Detects feature drift using KS test
- Triggers alert if >50% features drift

### 5. Infrastructure

#### Terraform Resources

```
terraform/
├── main.tf          # Provider, APIs
├── storage.tf       # GCS buckets
├── bigquery.tf      # Datasets
├── iam.tf           # Service accounts
├── cloud_run.tf     # Services & Jobs
├── scheduler.tf     # Cron triggers
├── secrets.tf       # API keys
└── outputs.tf       # Resource references
```

#### Cost Optimization

| Strategy | Savings |
|----------|---------|
| Scale-to-zero API | ~$5/mo |
| Cloud Run Jobs (vs GKE) | ~$10/mo |
| GCS Registry (vs hosted MLflow) | ~$7/mo |
| BigQuery on-demand | Pay per query |

## Data Flow

### Training Data Flow

```
1. Data Simulation (daily)
   ├── Generate synthetic samples
   ├── Inject 30% spurious data
   └── Write to BigQuery raw

2. dbt Transform
   ├── Clean and type-cast (staging)
   ├── Filter spurious rows
   └── Materialize features (marts)

3. Training (weekly)
   ├── Load from marts
   ├── Split train/test (80/20)
   ├── Train CatBoost
   └── Register if meets thresholds
```

### Inference Data Flow

```
1. Request received at /predict
2. Validate 67 features (Pydantic)
3. Load model from memory (cached)
4. Generate prediction + probabilities
5. Calculate expected profit
6. Return interpretation
```

## Security

### Authentication

- **API Key**: Header-based authentication for /predict
- **Service Accounts**: Least privilege for each component
- **Secret Manager**: API keys stored securely

### Network

- **Cloud Run**: Ingress all, authenticated endpoints
- **BigQuery**: Private Google Access
- **GCS**: Uniform bucket-level access

## Deployment

### Blue/Green Strategy

```
1. Build new image
2. Deploy with --no-traffic
3. Run smoke tests on new revision
4. Shift 100% traffic
5. Keep previous revision (rollback ready)
```

### Rollback

```bash
# List revisions
gcloud run revisions list --service=customer-profitability-api

# Rollback to previous
gcloud run services update-traffic customer-profitability-api \
  --to-revisions=REVISION_NAME=100
```

## Operational Runbook

### Manual Training

```bash
gcloud run jobs execute customer-profitability-training --region=europe-west3
```

### Check Model Version

```bash
curl https://your-api-url/model/info
```

### View Logs

```bash
gcloud logging read "resource.type=cloud_run_job AND resource.labels.job_name=customer-profitability-training" --limit=100
```
