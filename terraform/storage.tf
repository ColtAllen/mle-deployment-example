# GCS Bucket
# Reference existing bucket (created outside terraform)

data "google_storage_bucket" "main" {
  name = "code-challenge-bucket"
}
