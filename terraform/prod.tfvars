# Production Environment Variables

project_id  = "customer-profitability-prod"
region      = "europe-west3"
environment = "prod"

# Keep at least 1 instance for low latency
api_min_instances = 1
api_max_instances = 5

# Production schedules
training_schedule = "0 2 * * 0"  # Weekly on Sunday at 2 AM
data_sim_schedule = "0 0 * * *"  # Daily at midnight

# API key should be set via environment variable or secret
# api_key = ""  # Set via TF_VAR_api_key

labels = {
  cost_center = "production"
}
