# BigQuery Dataset
# Reference existing dataset (created outside terraform)

data "google_bigquery_dataset" "main" {
  dataset_id = "bq_code_challenge"
  project    = var.project_id
}
