# IAM Configuration

# Service Account for API
resource "google_service_account" "api" {
  account_id   = "cust-profit-api"
  display_name = "Customer Profitability API Service Account"
  description  = "Service account for the prediction API"

  depends_on = [google_project_service.services]
}

# Service Account for Training Jobs
resource "google_service_account" "training" {
  account_id   = "cust-profit-training"
  display_name = "Customer Profitability Training Service Account"
  description  = "Service account for training and data jobs"

  depends_on = [google_project_service.services]
}

# API Service Account IAM Bindings
resource "google_storage_bucket_iam_member" "api_models_reader" {
  bucket = google_storage_bucket.models.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.api.email}"
}

# Training Service Account IAM Bindings
resource "google_storage_bucket_iam_member" "training_models_admin" {
  bucket = google_storage_bucket.models.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.training.email}"
}

resource "google_storage_bucket_iam_member" "training_data_admin" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.training.email}"
}

resource "google_storage_bucket_iam_member" "training_reports_admin" {
  bucket = google_storage_bucket.reports.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.training.email}"
}

# BigQuery IAM for Training
resource "google_bigquery_dataset_iam_member" "training_raw_reader" {
  dataset_id = google_bigquery_dataset.raw.dataset_id
  role       = "roles/bigquery.dataViewer"
  member     = "serviceAccount:${google_service_account.training.email}"
}

resource "google_bigquery_dataset_iam_member" "training_staging_editor" {
  dataset_id = google_bigquery_dataset.staging.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = "serviceAccount:${google_service_account.training.email}"
}

resource "google_bigquery_dataset_iam_member" "training_marts_editor" {
  dataset_id = google_bigquery_dataset.marts.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = "serviceAccount:${google_service_account.training.email}"
}

resource "google_project_iam_member" "training_bigquery_user" {
  project = var.project_id
  role    = "roles/bigquery.jobUser"
  member  = "serviceAccount:${google_service_account.training.email}"
}

# BigQuery IAM for Data Simulation (writes to raw)
resource "google_bigquery_dataset_iam_member" "training_raw_writer" {
  dataset_id = google_bigquery_dataset.raw.dataset_id
  role       = "roles/bigquery.dataEditor"
  member     = "serviceAccount:${google_service_account.training.email}"
}

# Vertex AI IAM for Training
resource "google_project_iam_member" "training_vertex_user" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.training.email}"
}
