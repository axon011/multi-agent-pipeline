output "service_url" {
  description = "Public URL of the demo."
  value       = google_cloud_run_v2_service.app.uri
}

output "image_repository" {
  description = "Push images here (CI uses it as GCP_IMAGE_REPO)."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}"
}

output "workload_identity_provider" {
  description = "GitHub repo variable GCP_WIF_PROVIDER."
  value       = google_iam_workload_identity_pool_provider.github.name
}

output "deployer_service_account" {
  description = "GitHub repo variable GCP_DEPLOY_SA."
  value       = google_service_account.deployer.email
}
