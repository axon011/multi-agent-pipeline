# Alert policies on the log-based metrics in monitoring.tf, plus a billing budget.

resource "google_monitoring_notification_channel" "email" {
  count        = var.alert_email == "" ? 0 : 1
  display_name = "Research pipeline alerts"
  type         = "email"
  labels = {
    email_address = var.alert_email
  }
}

locals {
  channels    = google_monitoring_notification_channel.email[*].id
  runs_metric = "metric.type=\"${local.metric_prefix}/${google_logging_metric.runs.name}\" AND resource.type=\"cloud_run_revision\""
}

# Error rate: failed runs / all runs over the last hour, as a ratio condition.
resource "google_monitoring_alert_policy" "error_rate" {
  display_name = "Research pipeline: error rate above ${var.error_rate_threshold * 100}%"
  combiner     = "OR"

  conditions {
    display_name = "error / all runs (1h) > ${var.error_rate_threshold}"
    condition_threshold {
      filter = "${local.runs_metric} AND metric.labels.status=\"error\""
      aggregations {
        alignment_period     = "3600s"
        per_series_aligner   = "ALIGN_SUM"
        cross_series_reducer = "REDUCE_SUM"
      }
      denominator_filter = local.runs_metric
      denominator_aggregations {
        alignment_period     = "3600s"
        per_series_aligner   = "ALIGN_SUM"
        cross_series_reducer = "REDUCE_SUM"
      }
      comparison      = "COMPARISON_GT"
      threshold_value = var.error_rate_threshold
      duration        = "0s"
      trigger {
        count = 1
      }
    }
  }

  alert_strategy {
    auto_close = "86400s"
  }

  documentation {
    mime_type = "text/markdown"
    content   = <<-EOT
      More than ${var.error_rate_threshold * 100}% of research runs failed in the last hour.
      Check: Logs Explorer with `jsonPayload.event="research_run" AND jsonPayload.status="error"`
      (the `error` field has the exception). Common causes: LLM key revoked or out of quota,
      provider outage, model name retired.
    EOT
  }

  notification_channels = local.channels
}

# Quality: median citation-grounding score from the Critic agent.
resource "google_monitoring_alert_policy" "quality" {
  display_name = "Research pipeline: citation quality below ${var.quality_threshold}"
  combiner     = "OR"

  conditions {
    display_name = "critic score p50 (1h) < ${var.quality_threshold}"
    condition_threshold {
      filter = "metric.type=\"${local.metric_prefix}/${google_logging_metric.quality.name}\" AND resource.type=\"cloud_run_revision\""
      aggregations {
        alignment_period     = "3600s"
        per_series_aligner   = "ALIGN_PERCENTILE_50"
        cross_series_reducer = "REDUCE_MEAN"
      }
      comparison      = "COMPARISON_LT"
      threshold_value = var.quality_threshold
      duration        = "0s"
      trigger {
        count = 1
      }
    }
  }

  alert_strategy {
    auto_close = "86400s"
  }

  documentation {
    mime_type = "text/markdown"
    content   = <<-EOT
      The median Critic grounding score over the last hour fell below ${var.quality_threshold}:
      reports cite sources that do not back their claims. Check the low-scoring traces in
      Langfuse (score `citation_grounding`), then the model, the prompts, and whether a
      search source started returning empty snippets.
    EOT
  }

  notification_channels = local.channels
}

# Billing guard on top of the in-app spend cap: email billing admins at
# 50/90/100% of the monthly budget. Optional (needs billing account access).
data "google_project" "this" {
  project_id = var.project_id
}

resource "google_billing_budget" "monthly" {
  count           = var.billing_account_id == "" ? 0 : 1
  billing_account = var.billing_account_id
  display_name    = "research-pipeline monthly"

  budget_filter {
    projects = ["projects/${data.google_project.this.number}"]
  }

  amount {
    specified_amount {
      currency_code = var.budget_currency
      units         = tostring(var.monthly_budget)
    }
  }

  dynamic "threshold_rules" {
    for_each = [0.5, 0.9, 1.0]
    content {
      threshold_percent = threshold_rules.value
    }
  }

  depends_on = [google_project_service.apis]
}
