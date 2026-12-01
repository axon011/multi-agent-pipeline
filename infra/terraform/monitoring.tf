# Live monitoring. The app writes one JSON line per run to stdout
# (app/monitoring.py, "event": "research_run"). Cloud Logging stores it as
# jsonPayload; these log-based metrics turn the fields into time series.

locals {
  run_log_filter = join(" AND ", [
    "resource.type=\"cloud_run_revision\"",
    "resource.labels.service_name=\"${var.service_name}\"",
    "jsonPayload.event=\"research_run\"",
  ])
  metric_prefix = "logging.googleapis.com/user"
}

# Count of runs that reached the pipeline, labelled ok / error.
# Error rate = error / all, computed in the alert policy and dashboard.
resource "google_logging_metric" "runs" {
  name   = "research_runs"
  filter = "${local.run_log_filter} AND (jsonPayload.status=\"ok\" OR jsonPayload.status=\"error\")"

  metric_descriptor {
    metric_kind  = "DELTA"
    value_type   = "INT64"
    unit         = "1"
    display_name = "Research runs"
    labels {
      key        = "status"
      value_type = "STRING"
    }
  }
  label_extractors = {
    status = "EXTRACT(jsonPayload.status)"
  }
  depends_on = [google_project_service.apis]
}

# Runs turned away by the guards (rate limit, daily caps, busy).
resource "google_logging_metric" "rejected" {
  name   = "research_runs_rejected"
  filter = "${local.run_log_filter} AND jsonPayload.status=\"rejected\""
  metric_descriptor {
    metric_kind  = "DELTA"
    value_type   = "INT64"
    unit         = "1"
    display_name = "Research runs rejected by guards"
  }
  depends_on = [google_project_service.apis]
}

resource "google_logging_metric" "latency" {
  name            = "research_run_latency"
  filter          = "${local.run_log_filter} AND jsonPayload.status=\"ok\""
  value_extractor = "EXTRACT(jsonPayload.latency_s)"
  metric_descriptor {
    metric_kind  = "DELTA"
    value_type   = "DISTRIBUTION"
    unit         = "s"
    display_name = "Research run latency"
  }
  bucket_options {
    exponential_buckets { # 1 s .. ~2200 s
      num_finite_buckets = 20
      growth_factor      = 1.5
      scale              = 1
    }
  }
  depends_on = [google_project_service.apis]
}

resource "google_logging_metric" "cost" {
  name            = "research_run_cost"
  filter          = "${local.run_log_filter} AND jsonPayload.status=\"ok\""
  value_extractor = "EXTRACT(jsonPayload.cost_usd)"
  metric_descriptor {
    metric_kind  = "DELTA"
    value_type   = "DISTRIBUTION"
    unit         = "USD"
    display_name = "Research run cost"
  }
  bucket_options {
    exponential_buckets { # $0.0001 .. ~$100
      num_finite_buckets = 20
      growth_factor      = 2
      scale              = 0.0001
    }
  }
  depends_on = [google_project_service.apis]
}

resource "google_logging_metric" "tokens" {
  name            = "research_run_tokens"
  filter          = "${local.run_log_filter} AND jsonPayload.status=\"ok\""
  value_extractor = "EXTRACT(jsonPayload.total_tokens)"
  metric_descriptor {
    metric_kind  = "DELTA"
    value_type   = "DISTRIBUTION"
    unit         = "1"
    display_name = "Research run tokens (in + out)"
  }
  bucket_options {
    exponential_buckets { # 100 .. ~3M
      num_finite_buckets = 16
      growth_factor      = 2
      scale              = 100
    }
  }
  depends_on = [google_project_service.apis]
}

# Quality signal: the Critic agent's citation-grounding score (0..1) per run.
resource "google_logging_metric" "quality" {
  name            = "research_run_quality"
  filter          = "${local.run_log_filter} AND jsonPayload.status=\"ok\" AND jsonPayload.critic_score>=0"
  value_extractor = "EXTRACT(jsonPayload.critic_score)"
  metric_descriptor {
    metric_kind  = "DELTA"
    value_type   = "DISTRIBUTION"
    unit         = "1"
    display_name = "Critic citation-grounding score"
  }
  bucket_options {
    linear_buckets {
      num_finite_buckets = 10
      width              = 0.1
      offset             = 0
    }
  }
  depends_on = [google_project_service.apis]
}

# --- Dashboard --------------------------------------------------------------------

locals {
  # One xyChart tile. `aligner` picks the statistic (ALIGN_SUM for counts,
  # ALIGN_PERCENTILE_50/95 for distributions).
  chart = {
    for k, v in {
      runs     = { title = "Runs per hour by status", metric = google_logging_metric.runs.name, series = [["ALIGN_SUM", "REDUCE_SUM", ["metric.label.status"], "STACKED_BAR"]] }
      rejected = { title = "Runs rejected by guards per hour", metric = google_logging_metric.rejected.name, series = [["ALIGN_SUM", "REDUCE_SUM", [], "STACKED_BAR"]] }
      latency  = { title = "Latency p50 / p95 (s)", metric = google_logging_metric.latency.name, series = [["ALIGN_PERCENTILE_50", "REDUCE_MEAN", [], "LINE"], ["ALIGN_PERCENTILE_95", "REDUCE_MEAN", [], "LINE"]] }
      cost     = { title = "Cost per run p50 (USD)", metric = google_logging_metric.cost.name, series = [["ALIGN_PERCENTILE_50", "REDUCE_MEAN", [], "LINE"]] }
      tokens   = { title = "Tokens per run p50", metric = google_logging_metric.tokens.name, series = [["ALIGN_PERCENTILE_50", "REDUCE_MEAN", [], "LINE"]] }
      quality  = { title = "Critic grounding score p50", metric = google_logging_metric.quality.name, series = [["ALIGN_PERCENTILE_50", "REDUCE_MEAN", [], "LINE"]] }
    } : k => v
  }
  chart_order = ["runs", "latency", "quality", "cost", "tokens", "rejected"]
}

resource "google_monitoring_dashboard" "pipeline" {
  dashboard_json = jsonencode({
    displayName = "Research pipeline (${var.service_name})"
    mosaicLayout = {
      columns = 12
      tiles = [
        for i, key in local.chart_order : {
          xPos   = (i % 2) * 6
          yPos   = floor(i / 2) * 4
          width  = 6
          height = 4
          widget = {
            title = local.chart[key].title
            xyChart = {
              dataSets = [
                for s in local.chart[key].series : {
                  plotType = s[3]
                  timeSeriesQuery = {
                    timeSeriesFilter = {
                      filter = "metric.type=\"${local.metric_prefix}/${local.chart[key].metric}\" resource.type=\"cloud_run_revision\""
                      aggregation = {
                        alignmentPeriod    = "3600s"
                        perSeriesAligner   = s[0]
                        crossSeriesReducer = s[1]
                        groupByFields      = s[2]
                      }
                    }
                  }
                }
              ]
            }
          }
        }
      ]
    }
  })
}
