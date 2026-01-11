# BigQuery Dataset
# Single dataset for all pipeline tables (raw, staging, marts)

resource "google_bigquery_dataset" "main" {
  dataset_id    = "bq_code_challenge"
  friendly_name = "Code Challenge"
  description   = "Customer group profitability prediction data"
  location      = var.bigquery_location

  labels = local.common_labels

  depends_on = [google_project_service.services]
}
