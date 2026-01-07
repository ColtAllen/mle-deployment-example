# Input Variables

variable "project_id" {
  description = "GCP project ID"
  type        = string
}

variable "region" {
  description = "GCP region for resources"
  type        = string
  default     = "europe-west3"
}

variable "environment" {
  description = "Environment name (dev, staging, prod)"
  type        = string
  default     = "dev"

  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "Environment must be one of: dev, staging, prod"
  }
}

# API Configuration
variable "api_image" {
  description = "Docker image for API service"
  type        = string
  default     = ""
}

variable "api_min_instances" {
  description = "Minimum instances for API service (0 for scale to zero)"
  type        = number
  default     = 0
}

variable "api_max_instances" {
  description = "Maximum instances for API service"
  type        = number
  default     = 3
}

# Training Job Configuration
variable "training_image" {
  description = "Docker image for training job"
  type        = string
  default     = ""
}

variable "training_schedule" {
  description = "Cron schedule for training job (empty to disable)"
  type        = string
  default     = "0 2 * * 0" # Weekly on Sunday at 2 AM
}

# Data Simulation Job Configuration
variable "data_sim_image" {
  description = "Docker image for data simulation job"
  type        = string
  default     = ""
}

variable "data_sim_schedule" {
  description = "Cron schedule for data simulation job"
  type        = string
  default     = "0 0 * * *" # Daily at midnight
}

# BigQuery Configuration
variable "bigquery_location" {
  description = "BigQuery dataset location"
  type        = string
  default     = "EU"
}

# API Authentication
variable "api_key" {
  description = "API key for authentication (leave empty to disable)"
  type        = string
  default     = ""
  sensitive   = true
}

# Labels
variable "labels" {
  description = "Labels to apply to all resources"
  type        = map(string)
  default     = {}
}
