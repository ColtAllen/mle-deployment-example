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
output "gcs_bucket" {
  description = "GCS bucket for all pipeline data"
  value       = data.google_storage_bucket.main.name
}

# BigQuery Outputs
output "bigquery_dataset" {
  description = "BigQuery dataset"
  value       = data.google_bigquery_dataset.main.dataset_id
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

# Service Accounts
output "training_service_account" {
  description = "Service account email for training job"
  value       = google_service_account.training.email
}

output "data_sim_service_account" {
  description = "Service account email for data simulation job"
  value       = google_service_account.data_sim.email
}
