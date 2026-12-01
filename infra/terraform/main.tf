# Core service: APIs, image registry, secrets, runtime identity, Cloud Run.

locals {
  apis = [
    "run.googleapis.com",
    "artifactregistry.googleapis.com",
    "secretmanager.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "sts.googleapis.com",
    "logging.googleapis.com",
    "monitoring.googleapis.com",
    "cloudresourcemanager.googleapis.com",
    "billingbudgets.googleapis.com",
    "storage.googleapis.com",
  ]

  # Plain (non-secret) configuration for the container.
  plain_env = {
    DEMO_MODE              = "true"
    LLM_BACKEND            = "openai"
    LLM_BASE_URL           = var.llm_base_url
    LLM_MODEL              = var.llm_model
    LLM_MAX_TOKENS         = tostring(var.llm_max_tokens)
    PRICE_INPUT_PER_MTOK   = tostring(var.price_input_per_mtok)
    PRICE_OUTPUT_PER_MTOK  = tostring(var.price_output_per_mtok)
    REQUEST_TOKEN_BUDGET   = tostring(var.request_token_budget)
    RATE_LIMIT_PER_IP      = tostring(var.rate_limit_per_ip)
    RATE_LIMIT_WINDOW_S    = tostring(var.rate_limit_window_s)
    DAILY_REQUEST_CAP      = tostring(var.daily_request_cap)
    DAILY_SPEND_CAP_USD    = tostring(var.daily_spend_cap_usd)
    MAX_CONCURRENT_RUNS    = tostring(var.max_concurrent_runs)
    LOG_LEVEL              = "INFO"
    CREWAI_TRACING_ENABLED = "false"
    LANGFUSE_HOST          = var.langfuse_host
    LANGFUSE_ENVIRONMENT   = "prod"
    BUDGET_STATE_BUCKET    = google_storage_bucket.guard_state.name
  }

  # env var name => Secret Manager secret id. Values are never in Terraform:
  # add them with `gcloud secrets versions add` (see docs/DEPLOY.md).
  secret_env = merge(
    { LLM_API_KEY = google_secret_manager_secret.llm_api_key.secret_id },
    var.enable_langfuse ? {
      LANGFUSE_PUBLIC_KEY = google_secret_manager_secret.langfuse["public"].secret_id
      LANGFUSE_SECRET_KEY = google_secret_manager_secret.langfuse["secret"].secret_id
    } : {}
  )
}

resource "google_project_service" "apis" {
  for_each           = toset(local.apis)
  service            = each.value
  disable_on_destroy = false
}

# --- Image registry ---------------------------------------------------------------

resource "google_artifact_registry_repository" "images" {
  repository_id = "multi-agent-pipeline"
  location      = var.region
  format        = "DOCKER"
  description   = "Images for the research pipeline demo"

  # Storage is billed above 0.5 GB and the image is large (crewai, langchain), so keep the 3 newest.
  cleanup_policy_dry_run = false
  cleanup_policies {
    id     = "keep-3-newest"
    action = "KEEP"
    most_recent_versions {
      keep_count = 3
    }
  }
  cleanup_policies {
    id     = "delete-older-than-7d"
    action = "DELETE"
    condition {
      older_than = "604800s"
    }
  }

  depends_on = [google_project_service.apis]
}

# --- Secrets (containers only; values added out of band) --------------------------

resource "google_secret_manager_secret" "llm_api_key" {
  secret_id = "llm-api-key"
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret" "langfuse" {
  for_each  = toset(["public", "secret"])
  secret_id = "langfuse-${each.key}-key"
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

# --- Runtime identity: can read its secrets, nothing else -------------------------

resource "google_service_account" "runtime" {
  account_id   = "research-pipeline-run"
  display_name = "Research pipeline (Cloud Run runtime)"
}

resource "google_secret_manager_secret_iam_member" "runtime_reads_llm_key" {
  secret_id = google_secret_manager_secret.llm_api_key.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime.email}"
}

resource "google_secret_manager_secret_iam_member" "runtime_reads_langfuse" {
  for_each  = google_secret_manager_secret.langfuse
  secret_id = each.value.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.runtime.email}"
}

# --- Guard state: daily request/spend counters survive scale-to-zero -------------

resource "google_storage_bucket" "guard_state" {
  name                        = "${var.project_id}-guard-state"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true

  # Only today's counters matter; delete the file if untouched for a week.
  lifecycle_rule {
    condition {
      age = 7
    }
    action {
      type = "Delete"
    }
  }
}

resource "google_storage_bucket_iam_member" "runtime_guard_state" {
  bucket = google_storage_bucket.guard_state.name
  role   = "roles/storage.objectUser"
  member = "serviceAccount:${google_service_account.runtime.email}"
}

# --- Cloud Run service --------------------------------------------------------------

resource "google_cloud_run_v2_service" "app" {
  name                = var.service_name
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    service_account = google_service_account.runtime.email
    # A brief run takes 1-3 minutes; give the SSE stream room.
    timeout                          = "600s"
    max_instance_request_concurrency = 10

    scaling {
      # Scale to zero when idle (no cost), never more than one instance:
      # this is a hard ceiling on compute cost, and it keeps the in-memory
      # rate limiter and daily caps in app/guards.py consistent.
      min_instance_count = 0
      max_instance_count = 1
    }

    containers {
      image = var.image

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "1"
          memory = "1Gi"
        }
        cpu_idle          = true # only billed while serving requests
        startup_cpu_boost = true
      }

      dynamic "env" {
        for_each = local.plain_env
        content {
          name  = env.key
          value = env.value
        }
      }

      dynamic "env" {
        for_each = local.secret_env
        content {
          name = env.key
          value_source {
            secret_key_ref {
              secret  = env.value
              version = "latest"
            }
          }
        }
      }

      startup_probe {
        http_get {
          path = "/health"
        }
        initial_delay_seconds = 2
        period_seconds        = 5
        failure_threshold     = 12
      }
    }
  }

  lifecycle {
    # CI deploys new images with `gcloud run deploy`; don't roll them back.
    ignore_changes = [
      template[0].containers[0].image,
      client,
      client_version,
    ]
  }

  depends_on = [
    google_project_service.apis,
    google_secret_manager_secret_iam_member.runtime_reads_llm_key,
    google_secret_manager_secret_iam_member.runtime_reads_langfuse,
    google_storage_bucket_iam_member.runtime_guard_state,
  ]
}

# Public demo: anyone with the URL may call it. Abuse is handled in the app
# (app/guards.py) and by max_instance_count above.
resource "google_cloud_run_v2_service_iam_member" "public" {
  name     = google_cloud_run_v2_service.app.name
  location = google_cloud_run_v2_service.app.location
  role     = "roles/run.invoker"
  member   = "allUsers"
}
