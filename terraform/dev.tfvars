# Development Environment Variables

project_id  = "customer-profitability-dev"
region      = "europe-west3"
environment = "dev"

# Scale to zero for cost savings
api_min_instances = 0
api_max_instances = 2

# Schedule jobs less frequently in dev
training_schedule = "0 2 * * 0"  # Weekly on Sunday
data_sim_schedule = "0 0 * * *"  # Daily

# No API key in dev (easier testing)
api_key = ""

labels = {
  cost_center = "development"
}
