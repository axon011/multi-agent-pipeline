terraform {
  required_version = ">= 1.6"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.0"
    }
  }

  # shortcut: state is local (terraform.tfstate next to this file, gitignored), so only
  # one machine can run apply. upgrade: once a second person or CI runs terraform,
  # move it to a GCS bucket: backend "gcs" { bucket = "<project>-tfstate" prefix = "demo" }
}

provider "google" {
  project = var.project_id
  region  = var.region

  # The Billing Budgets API needs a quota project when called with user
  # credentials (gcloud auth application-default login).
  user_project_override = true
  billing_project       = var.project_id
}
