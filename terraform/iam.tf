# IAM Configuration

# Service Account for API
resource "google_service_account" "api" {
  account_id   = "code-challenge-api"
  display_name = "Code Challenge API Service Account"
  description  = "Service account for the prediction API"

  depends_on = [google_project_service.services]
}

# Service Account for Training Job
resource "google_service_account" "training" {
  account_id   = "code-challenge-training"
  display_name = "Code Challenge Training Service Account"
  description  = "Service account for ML training job"

  depends_on = [google_project_service.services]
}

# Service Account for Data Simulation Job
resource "google_service_account" "data_sim" {
  account_id   = "code-challenge-data-sim"
  display_name = "Code Challenge Data Simulation Service Account"
  description  = "Service account for data simulation and ETL job"

  depends_on = [google_project_service.services]
}

# API Service Account - GCS read for models
resource "google_storage_bucket_iam_member" "api_bucket_reader" {
  bucket = data.google_storage_bucket.main.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.api.email}"
}

# Training Service Account - GCS read/write
resource "google_storage_bucket_iam_member" "training_bucket_admin" {
  bucket = data.google_storage_bucket.main.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.training.email}"
}

# Training Service Account - BigQuery read/write
resource "google_bigquery_dataset_iam_member" "training_bq_editor" {
  dataset_id = data.google_bigquery_dataset.main.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = "serviceAccount:${google_service_account.training.email}"
}

resource "google_project_iam_member" "training_bq_job_user" {
  project = var.project_id
  role    = "roles/bigquery.jobUser"
  member  = "serviceAccount:${google_service_account.training.email}"
}

# Training Service Account - Vertex AI
resource "google_project_iam_member" "training_vertex_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.training.email}"
}

# Data Sim Service Account - GCS read/write
resource "google_storage_bucket_iam_member" "data_sim_bucket_admin" {
  bucket = data.google_storage_bucket.main.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.data_sim.email}"
}

# Data Sim Service Account - BigQuery read/write
resource "google_bigquery_dataset_iam_member" "data_sim_bq_editor" {
  dataset_id = data.google_bigquery_dataset.main.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = "serviceAccount:${google_service_account.data_sim.email}"
}

resource "google_project_iam_member" "data_sim_bq_job_user" {
  project = var.project_id
  role    = "roles/bigquery.jobUser"
  member  = "serviceAccount:${google_service_account.data_sim.email}"
}

# Data Sim Service Account - Cloud Run invoker (to trigger training job)
resource "google_cloud_run_v2_job_iam_member" "data_sim_invoke_training" {
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_job.training.name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.data_sim.email}"
}
