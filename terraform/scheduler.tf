# Cloud Scheduler Jobs

# Training Schedule
resource "google_cloud_scheduler_job" "training" {
  count = var.training_schedule != "" ? 1 : 0

  name        = "${local.project_name}-training-schedule"
  description = "Scheduled model training job"
  schedule    = var.training_schedule
  time_zone   = "UTC"
  region      = var.region

  http_target {
    http_method = "POST"
    uri         = "https://${var.region}-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/${var.project_id}/jobs/${google_cloud_run_v2_job.training.name}:run"

    oauth_token {
      service_account_email = google_service_account.training.email
    }
  }

  retry_config {
    retry_count = 1
  }

  depends_on = [google_project_service.services]
}

# Data Simulation Schedule
resource "google_cloud_scheduler_job" "data_sim" {
  count = var.data_sim_schedule != "" ? 1 : 0

  name        = "${local.project_name}-data-sim-schedule"
  description = "Scheduled data simulation job"
  schedule    = var.data_sim_schedule
  time_zone   = "UTC"
  region      = var.region

  http_target {
    http_method = "POST"
    uri         = "https://${var.region}-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/${var.project_id}/jobs/${google_cloud_run_v2_job.data_sim.name}:run"

    oauth_token {
      service_account_email = google_service_account.training.email
    }
  }

  retry_config {
    retry_count = 1
  }

  depends_on = [google_project_service.services]
}

# Grant scheduler permission to invoke Cloud Run jobs
resource "google_project_iam_member" "scheduler_run_invoker" {
  project = var.project_id
  role    = "roles/run.invoker"
  member  = "serviceAccount:${google_service_account.training.email}"
}
