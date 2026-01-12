# Architecture Documentation

## System Architecture

The Customer Profitability Prediction Pipeline is a serverless ML system built on Google Cloud Platform with a focus on cost efficiency (<$30/month) and operational simplicity.

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              Cloud Scheduler                                │
│                (Weekly Data Sim + ETL + Conditional Model Training)         │
└────────────────────────────┬───────────────────────────────────────────────-┘
                             │ Triggers
                             ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Cloud Run Jobs                                    │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐           │
│  │   Data Sim Job   │  │  Training Job    │  │   dbt Job        │           │
│  │  (30% spurious)  │  │   (CatBoost)     │  │   transforms)    │           │
│  └────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘           │
└───────────┼─────────────────────┼─────────────────────┼─────────────────────┘
            │                     │                     │
            ▼                     ▼                     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                              BigQuery                                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐                     │
│  │     raw      │─▶│   staging    │─▶│    marts     │                     │
│  │  (ingested)  │  │   (cleaned)  │  │  (features)  │                     │
│  └──────────────┘  └──────────────┘  └──────────────┘                     │
└───────────────────────────────────────────────────────────────────────────┘
            ▲                     │
            │                     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                           Cloud Storage                                   │
│  ┌──────────────┐  ┌──────────────┐                                       │
│  │  raw.parquet │  │   catboost/  │                                       │
│  │  (bootstrap) │  │   (models)   │                                       │
│  └──────────────┘  └──────────────┘                                       │
└───────────────────────────────────────────────────────────────────────────┘
            │                     │
            │                     ▼
            │       ┌───────────────────────────────────────────────────────┐
            │       │                        Vertex AI                      │
            │       │  ┌──────────────┐  ┌──────────────┐                   │
            │       │  │  Experiments │  │    Model     │                   │
            │       │  │  (metrics)   │  │   Registry   │                   │
            │       │  └──────────────┘  └──────────────┘                   │
            │       └───────────────────────────────────────────────────────┘
            │                     │
            ▼                     ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                           Cloud Run Service                               │
│  ┌─────────────────────────────────────────────────────────────────────┐  │
│  │                    Litestar (Scale-to-Zero)                         │  │
│  │  /predict/batch  /predict/demo  /health  /schema/rapidoc            │  │
│  └─────────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────────────────────────────────────────┘
```

### High-Level Architecture (Mermaid)

```mermaid
flowchart TB
    subgraph Orchestration["Orchestration"]
        SCHED[Cloud Scheduler<br/>Weekly Triggers]
    end

    subgraph Jobs["Cloud Run Jobs"]
        SIM[Data Sim Job<br/>30% Spurious]
        DBT[dbt Job<br/>Transforms]
        TRAIN[Training Job<br/>CatBoost]
    end

    subgraph Data["BigQuery"]
        RAW[(raw)]
        STG[(staging)]
        MARTS[(marts)]
    end

    subgraph Storage["Cloud Storage"]
        PARQUET[raw.parquet<br/>Bootstrap Source]
        MODELS[catboost/<br/>Models]
    end

    subgraph MLOps["Vertex AI"]
        EXP[Experiments]
        REG[Model Registry]
    end

    subgraph Serving["Cloud Run Service"]
        API[Litestar API<br/>Scale-to-Zero]
    end

    SCHED --> SIM
    SCHED --> DBT
    SCHED --> TRAIN

    PARQUET --> SIM
    SIM --> RAW
    RAW --> DBT
    DBT --> STG
    STG --> MARTS

    MARTS -->|Conditional| TRAIN
    TRAIN --> EXP
    TRAIN --> REG
    TRAIN --> MODELS

    MODELS --> API
    REG --> API
```

### Container Diagram

```mermaid
flowchart LR
    subgraph GCP["Google Cloud Platform"]
        subgraph CloudRun["Cloud Run"]
            API["API Service<br/>Litestar"]
            TRAIN_JOB["Training Job"]
            DBT_JOB["dbt Job"]
            SIM_JOB["Data Sim Job"]
        end

        subgraph DataServices["Data Services"]
            BQ[(BigQuery)]
            GCS[(Cloud Storage)]
            SM[Secret Manager]
        end

        subgraph MLServices["ML Services"]
            VAI[Vertex AI<br/>Experiments + Registry]
        end

        AR[Artifact Registry]
    end

    API --> GCS
    API --> VAI
    TRAIN_JOB --> GCS
    TRAIN_JOB --> VAI
    TRAIN_JOB --> BQ
    DBT_JOB --> BQ
    SIM_JOB --> BQ
    SIM_JOB --> GCS
    API --> SM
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
│   ├── stg_raw.sql               # Type casting, cleaning
│   └── schema.yml                # Source definitions
└── marts/
    ├── mart_features.sql         # 67 pre-campaign features
    ├── mart_targets.sql          # Target variable + post-campaign
    ├── dim_feature_metadata.sql  # Drift metrics, RETRAIN_FLAG
    └── schema.yml                # Data quality tests
```

#### Conditional Retraining (RETRAIN_FLAG)

The `dim_feature_metadata` model calculates per-batch statistics and sets `RETRAIN_FLAG = TRUE` when:
- First batch (no prior model exists)
- Feature drift detected (Z-score > threshold)
- Label distribution shift > 10%
- Feature samples out-of-range

### 2. Training Pipeline

#### Training Job Flow

```
1. Check RETRAIN_FLAG
   └── Query dim_feature_metadata from BigQuery
   └── Exit early if FALSE (no retraining needed)

2. Load Data
   └── BigQuery marts → pandas DataFrame

3. Train Model
   └── K-fold CV to find optimal iterations
   └── CatBoost with early stopping

4. Evaluate
   └── Accuracy + Profit metrics (632% lift target)
   └── Log to Vertex AI experiments

5. Register
   └── Upload model.cbm to GCS
   └── Update latest_uri.txt pointer
```

#### Training Pipeline (Mermaid)

```mermaid
flowchart TB
    subgraph Trigger["Trigger"]
        FLAG{RETRAIN_FLAG<br/>= TRUE?}
    end

    subgraph Training["Training Job"]
        FETCH[Fetch Features + Targets<br/>from BigQuery marts]
        SPLIT[Train/Test Split]
        CV[K-Fold Cross Validation]
        TRAIN[Train Final CatBoost]
        EVAL[Evaluate Metrics]
    end

    subgraph Outputs["Outputs"]
        GCS[Upload model.cbm<br/>to GCS]
        VAI[Log Metrics<br/>to Vertex AI]
        PTR[Update latest_uri.txt]
    end

    FLAG -->|Yes| FETCH
    FLAG -->|No| EXIT[Exit Early]
    FETCH --> SPLIT
    SPLIT --> CV
    CV --> TRAIN
    TRAIN --> EVAL
    EVAL --> GCS
    EVAL --> VAI
    GCS --> PTR
```

#### Model Registry Structure

```
gs://{bucket}/
├── catboost/
│   ├── {timestamp}/
│   │   └── model.cbm       # Trained model binary
│   └── latest/
│       └── model.cbm       # Symlink to latest version
├── models/
│   └── latest_uri.txt      # URI pointer for API discovery
└── plots/
    └── {timestamp}/        # SHAP plots, confusion matrices
```

### 3. Serving Layer

#### API Architecture

```
Litestar Application
├── Lifespan
│   └── Load model from GCS on startup (app.state.model)
├── Routes
│   ├── /predict/batch         # POST - Authenticated (1-100 samples)
│   ├── /predict/demo          # GET - Public (random data)
│   ├── /predict/example-request  # GET - Public (payload template)
│   ├── /health                # GET - Public
│   └── /schema/rapidoc        # GET - Interactive docs
└── Exception Handlers
    └── PredictionError with structured responses
```

### 4. Monitoring & Drift Detection

#### dbt Data Quality Tests

- Schema tests: unique, not_null, accepted_values
- Custom tests for data integrity
- Runs as part of dbt pipeline

#### dbt-Based Drift Metrics

- Calculated in `dim_feature_metadata` model
- Per-feature statistics: mean, std, min, max, median
- Z-score threshold for feature drift detection
- Label distribution tracking
- Sets `RETRAIN_FLAG` for training job

#### Future: Vertex AI Model Monitoring

- Concept drift detection on prediction distributions
- Predictive drift alerts for model degradation
- Integration with Cloud Monitoring dashboards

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
1. Data Simulation (scheduled via Cloud Scheduler)
   ├── Generate synthetic samples via bootstrap
   ├── 30% probability of drift injection
   └── Write to BigQuery bq_raw

2. dbt Transform (triggered after data sim)
   ├── stg_raw: Clean and type-cast
   ├── mart_features: 67 pre-campaign features
   ├── mart_targets: Target + post-campaign
   └── dim_feature_metadata: Calculate RETRAIN_FLAG

3. Training (conditional on RETRAIN_FLAG)
   ├── Check RETRAIN_FLAG, exit if FALSE
   ├── Load from marts
   ├── K-fold CV for optimal iterations
   ├── Train final CatBoost model
   ├── Log metrics to Vertex AI
   └── Upload to GCS, update latest_uri.txt
```

#### Training Data Flow (Mermaid)

```mermaid
flowchart TB
    subgraph Ingestion["Data Ingestion"]
        GCS_RAW[GCS: raw.parquet]
        SIM[Data Sim Job<br/>30% Spurious]
    end

    subgraph Warehouse["BigQuery"]
        RAW[(raw)]
        STG[(staging)]
        MARTS[(marts)]
        META[(dim_feature_metadata)]
    end

    subgraph Transform["dbt Transforms"]
        DBT_STG[stg_raw]
        DBT_FEAT[mart_features]
        DBT_TARG[mart_targets]
        DBT_META[dim_feature_metadata<br/>RETRAIN_FLAG]
    end

    subgraph Training["Conditional Training"]
        CHECK{RETRAIN_FLAG?}
        TRAIN[Training Job]
        VAI[Vertex AI]
        GCS_MODEL[GCS: model.cbm]
    end

    GCS_RAW --> SIM
    SIM --> RAW
    RAW --> DBT_STG
    DBT_STG --> STG
    STG --> DBT_FEAT
    STG --> DBT_TARG
    STG --> DBT_META
    DBT_FEAT --> MARTS
    DBT_TARG --> MARTS
    DBT_META --> META

    META --> CHECK
    CHECK -->|TRUE| TRAIN
    MARTS --> TRAIN
    TRAIN --> VAI
    TRAIN --> GCS_MODEL
```

### Inference Data Flow

```
1. Request received at /predict/batch
2. Validate features (msgspec schemas)
3. Coerce categorical features
4. Load model from app.state (cached at startup)
5. Generate prediction (class label)
6. Return JSON: prediction, interpretation, model_version, timestamp
```

#### Inference Flow (Mermaid)

```mermaid
flowchart LR
    subgraph Client["API Client"]
        REQ[POST /predict/batch]
    end

    subgraph API["Litestar API"]
        VAL[Validate Features<br/>msgspec]
        COERCE[Coerce Categoricals]
        PREDICT[CatBoost Predict]
        FORMAT[Format Response]
    end

    subgraph State["App State"]
        MODEL[Cached Model]
    end

    REQ --> VAL
    VAL --> COERCE
    COERCE --> PREDICT
    MODEL --> PREDICT
    PREDICT --> FORMAT
    FORMAT --> RESP[JSON Response]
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

#### Deployment Flow (Mermaid)

```mermaid
flowchart LR
    subgraph GitHub["GitHub"]
        REPO[Repository]
        GHA[GitHub Actions]
    end

    subgraph CI["CI Pipeline"]
        LINT[Ruff + MyPy]
        TEST[Pytest]
        SEC[Bandit]
    end

    subgraph CD["CD Pipeline"]
        BUILD[Docker Build]
        PUSH[Push to<br/>Artifact Registry]
    end

    subgraph Deploy["Cloud Run"]
        GREEN[Deploy Green<br/>No Traffic]
        SMOKE[Smoke Test]
        SHIFT[Shift Traffic<br/>100%]
    end

    REPO --> GHA
    GHA --> LINT
    GHA --> TEST
    GHA --> SEC
    LINT --> BUILD
    TEST --> BUILD
    SEC --> BUILD
    BUILD --> PUSH
    PUSH --> GREEN
    GREEN --> SMOKE
    SMOKE -->|Pass| SHIFT
    SMOKE -->|Fail| ROLLBACK[Keep Blue]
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

### Check API Health

```bash
curl https://code-challenge-api-887551700802.europe-west3.run.app/health
```

### View Logs

```bash
gcloud logging read "resource.type=cloud_run_job AND resource.labels.job_name=customer-profitability-training" --limit=100
```
