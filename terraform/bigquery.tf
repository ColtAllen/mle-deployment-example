# BigQuery Datasets

# Raw data dataset
resource "google_bigquery_dataset" "raw" {
  dataset_id    = "raw"
  friendly_name = "Raw Data"
  description   = "Raw ingested customer group data"
  location      = var.bigquery_location

  labels = local.common_labels

  depends_on = [google_project_service.services]
}

# Staging dataset (dbt staging models)
resource "google_bigquery_dataset" "staging" {
  dataset_id    = "staging"
  friendly_name = "Staging"
  description   = "Staging models from dbt"
  location      = var.bigquery_location

  labels = local.common_labels

  depends_on = [google_project_service.services]
}

# Marts dataset (dbt mart models)
resource "google_bigquery_dataset" "marts" {
  dataset_id    = "marts"
  friendly_name = "Marts"
  description   = "Mart models for ML training"
  location      = var.bigquery_location

  labels = local.common_labels

  depends_on = [google_project_service.services]
}
