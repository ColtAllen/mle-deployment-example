# GCS Bucket
# Single bucket for all pipeline data (models, plots, raw data)

resource "google_storage_bucket" "main" {
  name     = "code-challenge-bucket"
  location = var.region

  uniform_bucket_level_access = true
  force_destroy               = var.environment != "prod"

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      num_newer_versions = 5
    }
    action {
      type = "Delete"
    }
  }

  labels = local.common_labels

  depends_on = [google_project_service.services]
}
