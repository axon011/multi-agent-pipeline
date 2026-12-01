variable "project_id" {
  description = "GCP project that hosts the demo."
  type        = string
}

variable "region" {
  description = "Region for Cloud Run and Artifact Registry. europe-west1 is a Tier 1 (cheapest) EU region."
  type        = string
  default     = "europe-west1"
}

variable "service_name" {
  description = "Cloud Run service name. Also used in log and metric filters."
  type        = string
  default     = "research-pipeline"
}

variable "github_repo" {
  description = "owner/name of the GitHub repo allowed to deploy through Workload Identity Federation."
  type        = string
  default     = "axon011/multi-agent-pipeline"
}

variable "image" {
  description = <<-EOT
    Container image for the first deploy only. CI replaces it on every push to
    main and Terraform ignores later image changes, so leave the placeholder.
  EOT
  type        = string
  default     = "us-docker.pkg.dev/cloudrun/container/hello"
}

# --- LLM ---------------------------------------------------------------------

variable "llm_base_url" {
  description = "OpenAI-compatible endpoint. Default: Gemini API's OpenAI compatibility layer."
  type        = string
  default     = "https://generativelanguage.googleapis.com/v1beta/openai/"
}

variable "llm_model" {
  description = "Cheap default worker model. Check the provider's price page before changing."
  type        = string
  default     = "gemini-3.1-flash-lite"
}

variable "price_input_per_mtok" {
  description = "USD per 1M input tokens for llm_model. Drives the cost numbers and the daily spend cap."
  type        = number
  default     = 0.25
}

variable "price_output_per_mtok" {
  description = "USD per 1M output tokens for llm_model."
  type        = number
  default     = 1.50
}

# --- Demo guards --------------------------------------------------------------

variable "llm_max_tokens" {
  description = "Max output tokens per LLM call."
  type        = number
  default     = 1200
}

variable "request_token_budget" {
  description = "Max tokens (in + out) one research request may use before it is stopped."
  type        = number
  default     = 60000
}

variable "rate_limit_per_ip" {
  description = "Runs allowed per client IP per rate_limit_window_s."
  type        = number
  default     = 5
}

variable "rate_limit_window_s" {
  type    = number
  default = 3600
}

variable "daily_request_cap" {
  description = "Runs admitted per UTC day across all visitors."
  type        = number
  default     = 100
}

variable "daily_spend_cap_usd" {
  description = "No new runs once this much LLM spend (USD) has been counted today."
  type        = number
  default     = 1.0
}

variable "max_concurrent_runs" {
  type    = number
  default = 2
}

# --- Observability ------------------------------------------------------------

variable "enable_langfuse" {
  description = "Mount Langfuse keys from Secret Manager. Add the secret versions before enabling."
  type        = bool
  default     = false
}

variable "langfuse_host" {
  type    = string
  default = "https://cloud.langfuse.com"
}

variable "alert_email" {
  description = "Where alert emails go. Empty = alerts still open incidents in the console, no email."
  type        = string
  default     = ""
  sensitive   = true
}

variable "error_rate_threshold" {
  description = "Alert when the share of failed runs in an hour is above this."
  type        = number
  default     = 0.2
}

variable "quality_threshold" {
  description = "Alert when the median critic grounding score in an hour is below this. Measured baseline was 0.55 to 0.63 (measurements/local-claude-cli-*.md), so 0.5 flags a real drop, not normal runs."
  type        = number
  default     = 0.5
}

# --- Billing guard ------------------------------------------------------------

variable "billing_account_id" {
  description = "Billing account ID (XXXXXX-XXXXXX-XXXXXX) for a budget alert. Empty = no budget resource."
  type        = string
  default     = ""
}

variable "monthly_budget" {
  description = "Monthly budget amount in budget_currency; alerts at 50%, 90%, 100%."
  type        = number
  default     = 5
}

variable "budget_currency" {
  description = "Must match the billing account's currency."
  type        = string
  default     = "EUR"
}
