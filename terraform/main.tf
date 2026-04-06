# Main Terraform Configuration
# Code Challenge Pipeline

provider "google" {
  project = var.project_id
  region  = var.region
}

provider "google-beta" {
  project = var.project_id
  region  = var.region
}

# Local values
locals {
  project_name = "code-challenge"
  common_labels = merge(var.labels, {
    project     = local.project_name
    environment = var.environment
    managed_by  = "terraform"
  })
}

# Enable required APIs
resource "google_project_service" "services" {
  for_each = toset([
    "run.googleapis.com",
    "cloudbuild.googleapis.com",
    "cloudscheduler.googleapis.com",
    "bigquery.googleapis.com",
    "storage.googleapis.com",
    "secretmanager.googleapis.com",
    "artifactregistry.googleapis.com",
    "aiplatform.googleapis.com",
    "containeranalysis.googleapis.com", # For on-demand vulnerability scanning
  ])

  service            = each.value
  disable_on_destroy = false
}
