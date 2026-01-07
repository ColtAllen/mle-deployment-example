# Secret Manager Configuration

# API Key Secret
resource "google_secret_manager_secret" "api_key" {
  count = var.api_key != "" ? 1 : 0

  secret_id = "${local.project_name}-api-key"

  replication {
    auto {}
  }

  labels = local.common_labels

  depends_on = [google_project_service.services]
}

resource "google_secret_manager_secret_version" "api_key" {
  count = var.api_key != "" ? 1 : 0

  secret      = google_secret_manager_secret.api_key[0].id
  secret_data = var.api_key
}

# Grant API service account access to secret
resource "google_secret_manager_secret_iam_member" "api_key_accessor" {
  count = var.api_key != "" ? 1 : 0

  secret_id = google_secret_manager_secret.api_key[0].id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.api.email}"
}
