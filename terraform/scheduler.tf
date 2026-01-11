# Cloud Scheduler Jobs

# Data Simulation Schedule (primary trigger - runs on schedule)
resource "google_cloud_scheduler_job" "data_sim" {
  count = var.data_sim_schedule != "" ? 1 : 0

  name        = "${local.project_name}-data-sim-schedule"
  description = "Scheduled data simulation job - triggers training when conditions are met"
  schedule    = var.data_sim_schedule
  time_zone   = "UTC"
  region      = var.region

  http_target {
    http_method = "POST"
    uri         = "https://${var.region}-run.googleapis.com/v2/projects/${var.project_id}/locations/${var.region}/jobs/${google_cloud_run_v2_job.data_sim.name}:run"

    oauth_token {
      service_account_email = google_service_account.data_sim.email
    }
  }

  retry_config {
    retry_count = 1
  }

  depends_on = [google_project_service.services]
}

# Training Schedule (optional - training is normally triggered by data job)
resource "google_cloud_scheduler_job" "training" {
  count = var.training_schedule != "" ? 1 : 0

  name        = "${local.project_name}-training-schedule"
  description = "Scheduled model training job (optional - training can also be triggered by data job)"
  schedule    = var.training_schedule
  time_zone   = "UTC"
  region      = var.region

  http_target {
    http_method = "POST"
    uri         = "https://${var.region}-run.googleapis.com/v2/projects/${var.project_id}/locations/${var.region}/jobs/${google_cloud_run_v2_job.training.name}:run"

    oauth_token {
      service_account_email = google_service_account.training.email
    }
  }

  retry_config {
    retry_count = 1
  }

  depends_on = [google_project_service.services]
}

# Grant data_sim service account permission to invoke its own job (for scheduler)
resource "google_cloud_run_v2_job_iam_member" "scheduler_invoke_data_sim" {
  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_job.data_sim.name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.data_sim.email}"
}

# Grant training service account permission to invoke its own job (for scheduler)
resource "google_cloud_run_v2_job_iam_member" "scheduler_invoke_training" {
  count = var.training_schedule != "" ? 1 : 0

  project  = var.project_id
  location = var.region
  name     = google_cloud_run_v2_job.training.name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.training.email}"
}
