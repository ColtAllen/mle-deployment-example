# Output Values

output "project_id" {
  description = "GCP Project ID"
  value       = var.project_id
}

output "region" {
  description = "GCP Region"
  value       = var.region
}

# API Outputs
output "api_url" {
  description = "URL of the prediction API"
  value       = google_cloud_run_v2_service.api.uri
}

output "api_service_account" {
  description = "Service account email for the API"
  value       = google_service_account.api.email
}

# Storage Outputs
output "models_bucket" {
  description = "GCS bucket for model storage"
  value       = google_storage_bucket.models.name
}

output "data_bucket" {
  description = "GCS bucket for data"
  value       = google_storage_bucket.data.name
}

output "reports_bucket" {
  description = "GCS bucket for monitoring reports"
  value       = google_storage_bucket.reports.name
}

# BigQuery Outputs
output "bigquery_raw_dataset" {
  description = "BigQuery raw dataset"
  value       = google_bigquery_dataset.raw.dataset_id
}

output "bigquery_staging_dataset" {
  description = "BigQuery staging dataset"
  value       = google_bigquery_dataset.staging.dataset_id
}

output "bigquery_marts_dataset" {
  description = "BigQuery marts dataset"
  value       = google_bigquery_dataset.marts.dataset_id
}

# Artifact Registry
output "docker_registry" {
  description = "Docker registry URL"
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.main.repository_id}"
}

# Job Names (for manual triggers)
output "training_job_name" {
  description = "Cloud Run training job name"
  value       = google_cloud_run_v2_job.training.name
}

output "data_sim_job_name" {
  description = "Cloud Run data simulation job name"
  value       = google_cloud_run_v2_job.data_sim.name
}
