# Terraform Variables

project_id = "colt-allen-code-challenge"
region     = "europe-west3"

# Docker images (update after pushing to registry)
api_image      = "europe-west3-docker.pkg.dev/colt-allen-code-challenge/code-challenge/api:latest"
training_image = "europe-west3-docker.pkg.dev/colt-allen-code-challenge/code-challenge/ml:latest"
data_sim_image = "europe-west3-docker.pkg.dev/colt-allen-code-challenge/code-challenge/data:latest"

# Schedules
training_schedule = ""          # Triggered by data job, not scheduled
data_sim_schedule = "0 0 * * *" # Daily at midnight UTC
