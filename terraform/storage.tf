# GCS Buckets

# Model Registry Bucket
resource "google_storage_bucket" "models" {
  name     = "${var.project_id}-models"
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

# Data Bucket (for temporary data and exports)
resource "google_storage_bucket" "data" {
  name     = "${var.project_id}-data"
  location = var.region

  uniform_bucket_level_access = true
  force_destroy               = var.environment != "prod"

  lifecycle_rule {
    condition {
      age = 30
    }
    action {
      type = "Delete"
    }
  }

  labels = local.common_labels

  depends_on = [google_project_service.services]
}

# Reports Bucket (for monitoring reports)
resource "google_storage_bucket" "reports" {
  name     = "${var.project_id}-reports"
  location = var.region

  uniform_bucket_level_access = true
  force_destroy               = var.environment != "prod"

  lifecycle_rule {
    condition {
      age = 90
    }
    action {
      type = "Delete"
    }
  }

  labels = local.common_labels

  depends_on = [google_project_service.services]
}
