# Terraform Variables

project_id = "colt-allen-code-challenge"
region     = "europe-west3"

# Docker images (update after pushing to registry)
api_image      = "europe-west3-docker.pkg.dev/colt-allen-code-challenge/code-challenge/api:latest"
training_image = "europe-west3-docker.pkg.dev/colt-allen-code-challenge/code-challenge/ml:latest"
data_sim_image = "europe-west3-docker.pkg.dev/colt-allen-code-challenge/code-challenge/data:latest"

# Schedules
data_sim_schedule = "0 0 * * 0"  # Weekly at midnight UTC Sunday
training_schedule = "30 0 * * 0" # Triggered 30 min after data run
