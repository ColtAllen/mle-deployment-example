# Cloud Run Services and Jobs

# Artifact Registry for Docker images
resource "google_artifact_registry_repository" "main" {
  location      = var.region
  repository_id = local.project_name
  description   = "Docker images for ${local.project_name}"
  format        = "DOCKER"
  mode          = "STANDARD_REPOSITORY"

  # Cleanup old untagged images after 7 days
  cleanup_policies {
    id     = "delete-untagged"
    action = "DELETE"
    condition {
      tag_state  = "UNTAGGED"
      older_than = "604800s" # 7 days
    }
  }

  # Keep only last 5 versions of tagged images
  cleanup_policies {
    id     = "keep-recent-versions"
    action = "KEEP"
    most_recent_versions {
      keep_count = 5
    }
  }

  labels = local.common_labels

  depends_on = [google_project_service.services]
}

# API Service
resource "google_cloud_run_v2_service" "api" {
  name     = "${local.project_name}-api"
  location = var.region

  template {
    service_account = google_service_account.api.email

    scaling {
      min_instance_count = var.api_min_instances
      max_instance_count = var.api_max_instances
    }

    containers {
      image = var.api_image != "" ? var.api_image : "gcr.io/cloudrun/placeholder"

      ports {
        container_port = 8000
      }

      env {
        name  = "GCP_PROJECT"
        value = var.project_id
      }

      env {
        name  = "GCP_REGION"
        value = var.region
      }

      env {
        name  = "ENVIRONMENT"
        value = var.environment
      }

      dynamic "env" {
        for_each = var.api_key != "" ? [1] : []
        content {
          name = "API_KEY"
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.api_key[0].secret_id
              version = "latest"
            }
          }
        }
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "512Mi"
        }
      }

      startup_probe {
        http_get {
          path = "/health"
        }
        initial_delay_seconds = 5
        timeout_seconds       = 3
        period_seconds        = 10
        failure_threshold     = 3
      }

      liveness_probe {
        http_get {
          path = "/health"
        }
        timeout_seconds   = 3
        period_seconds    = 30
        failure_threshold = 3
      }
    }
  }

  traffic {
    type    = "TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST"
    percent = 100
  }

  labels = local.common_labels

  depends_on = [google_project_service.services]
}

# Allow unauthenticated access to API
resource "google_cloud_run_service_iam_member" "api_public" {
  location = google_cloud_run_v2_service.api.location
  service  = google_cloud_run_v2_service.api.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# Training Job
resource "google_cloud_run_v2_job" "training" {
  name     = "${local.project_name}-training"
  location = var.region

  template {
    template {
      service_account = google_service_account.training.email

      containers {
        image = var.training_image != "" ? var.training_image : "gcr.io/cloudrun/placeholder"

        args = ["--config", "/app/config.yaml"]

        env {
          name  = "GCP_PROJECT"
          value = var.project_id
        }

        env {
          name  = "GCP_REGION"
          value = var.region
        }

        env {
          name  = "ENVIRONMENT"
          value = var.environment
        }

        resources {
          limits = {
            cpu    = "2"
            memory = "4Gi"
          }
        }
      }

      timeout     = "3600s" # 1 hour
      max_retries = 1
    }
  }

  labels = local.common_labels

  depends_on = [google_project_service.services]
}

# Data Simulation Job
resource "google_cloud_run_v2_job" "data_sim" {
  name     = "${local.project_name}-data-sim"
  location = var.region

  template {
    template {
      service_account = google_service_account.data_sim.email

      containers {
        image = var.data_sim_image != "" ? var.data_sim_image : "gcr.io/cloudrun/placeholder"

        env {
          name  = "GCP_PROJECT"
          value = var.project_id
        }

        env {
          name  = "GCP_REGION"
          value = var.region
        }

        env {
          name  = "TRAINING_JOB_NAME"
          value = google_cloud_run_v2_job.training.name
        }

        resources {
          limits = {
            cpu    = "1"
            memory = "1Gi"
          }
        }
      }

      timeout     = "600s" # 10 minutes
      max_retries = 1
    }
  }

  labels = local.common_labels

  depends_on = [google_project_service.services]
}
