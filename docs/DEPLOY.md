# Deploying to Google Cloud Run

This is the one-time setup. After it, every push to `main` deploys by itself
through GitHub Actions. Run the commands from Git Bash in the repo root unless a
step says otherwise. Each command has a line on what it does.

Expected cost for a portfolio demo: **€0 to €2 a month.** Details at the end.

## 0. Tools

```bash
winget install Google.CloudSDK        # the gcloud CLI
terraform -version                    # already installed (winget HashiCorp.Terraform)
gh auth status                        # GitHub CLI, already logged in as axon011
```

## 1. Log in to Google Cloud

```bash
gcloud auth login
```
Opens the browser so `gcloud` can act as you.

```bash
gcloud auth application-default login
```
A second login, this one for Terraform. It stores "application default
credentials" that the Terraform Google provider picks up.

## 2. Create the project and attach billing (this is the step that needs a card)

```bash
export PROJECT_ID=research-pipeline-demo-$RANDOM   # project IDs are global, so add a suffix
gcloud projects create $PROJECT_ID --name="Research pipeline demo"
```
Creates an empty project. Everything below lives in it, so deleting the
project later deletes all of it.

```bash
gcloud billing accounts list
```
Shows your billing accounts. If the list is empty, create one at
https://console.cloud.google.com/billing (this asks for payment details; new
accounts get free trial credit). Copy the `ACCOUNT_ID` (format `XXXXXX-XXXXXX-XXXXXX`).

```bash
gcloud billing projects link $PROJECT_ID --billing-account=XXXXXX-XXXXXX-XXXXXX
gcloud config set project $PROJECT_ID
```
Cloud Run, Secret Manager and Artifact Registry refuse to start without billing,
even inside the free tier. The second line makes the project the default.

## 3. Get an LLM API key

The default model is Gemini Flash-Lite through Google's OpenAI-compatible
endpoint. Create a key at https://aistudio.google.com/apikey and pick the
project from step 2. Check the current model name and price at
https://ai.google.dev/gemini-api/docs/pricing. If either differs from
`llm_model`, `price_input_per_mtok` and `price_output_per_mtok` in
`infra/terraform/variables.tf`, override them in step 4. The prices drive the
cost numbers and the daily spend cap, so a wrong price means a wrong cap.

Any OpenAI-compatible provider works (OpenAI, OpenRouter, Groq, GLM). Set
`llm_base_url`, `llm_model` and the two prices to match.

## 4. Configure Terraform

```bash
cd infra/terraform
cp terraform.tfvars.example terraform.tfvars
```
`terraform.tfvars` is gitignored. Edit it and set at least
`project_id = "<your PROJECT_ID>"`. Optional lines: `alert_email`
(where alerts go), `billing_account_id` (adds a €5/month budget alert).

```bash
terraform init
```
Downloads the Google provider, pinned in `.terraform.lock.hcl`.

## 5. Create the secret first, then add its value

The Cloud Run service reads the LLM key from Secret Manager. A service that
points at an empty secret fails to start, so create the secret before the rest:

```bash
terraform apply -target=google_project_service.apis -target=google_secret_manager_secret.llm_api_key
```
`-target` limits this apply to the APIs and the empty secret. Type `yes`.
Enabling the APIs takes a minute or two.

```bash
read -rs LLM_KEY && printf '%s' "$LLM_KEY" | gcloud secrets versions add llm-api-key --data-file=- && unset LLM_KEY
```
`read -s` takes the key without echoing it or saving it in shell history.
`printf '%s'` avoids a trailing newline. The value goes to Secret Manager only,
never into Terraform state or the repo.

## 6. Plan, then apply everything

```bash
terraform plan -out tfplan
```
Prints every resource Terraform will create (about 40: Cloud Run service,
image registry, service accounts, Workload Identity pool, log-based metrics,
dashboard, two alert policies, guard-state bucket). Nothing is created yet. Read it.

```bash
terraform apply tfplan
```
Creates exactly what the plan showed. The service starts with Google's "hello"
placeholder image, because no image of ours exists yet. CI replaces it in step 8.

```bash
terraform output
```
Prints `service_url`, `workload_identity_provider` and
`deployer_service_account`. You need them in the next step.

## 7. Connect GitHub Actions (no keys)

```bash
gh variable set GCP_PROJECT_ID   --body "$PROJECT_ID"
gh variable set GCP_REGION       --body "europe-west1"
gh variable set GCP_WIF_PROVIDER --body "$(terraform output -raw workload_identity_provider)"
gh variable set GCP_DEPLOY_SA    --body "$(terraform output -raw deployer_service_account)"
```
These are repository variables, not secrets. They name things but grant
nothing. The deploy job proves who it is with GitHub's OIDC token, and the
Workload Identity provider only accepts tokens from `main` of
`axon011/multi-agent-pipeline`.

## 8. Deploy

Merge the pull request, or if it is already merged:

```bash
gh workflow run "CI/CD" --ref main
gh run watch
```
The deploy job builds the image, pushes it to Artifact Registry, deploys a new
Cloud Run revision and curls `/health` and `/config` on the live URL.

## 9. Check it is live

```bash
URL=$(terraform output -raw service_url)
curl -s $URL/health
curl -s $URL/config
```
Then open `$URL` in the browser and run one research task, and open `$URL/monitor`.

## 10. Take the real numbers for the README

```bash
cd ../..
python scripts/measure.py --base-url $URL --runs 5 --label cloud
```
Runs 5 real requests through the public endpoint (the default rate limit is
5 per IP per hour, so 5 is the most you can do in one go) and writes
`measurements/cloud-<timestamp>.md`. Copy the p50/p95 latency, cost per run
and critic score into the README "Measured numbers" table and commit both.

## Optional: Langfuse traces

```bash
read -rs K && printf '%s' "$K" | gcloud secrets versions add langfuse-public-key --data-file=- && unset K
read -rs K && printf '%s' "$K" | gcloud secrets versions add langfuse-secret-key --data-file=- && unset K
```
Then set `enable_langfuse = true` in `terraform.tfvars` and run
`terraform apply` again. Each request becomes one trace with a
`citation_grounding` score.

## What it costs

| Item | Free allowance | Demo usage | Expected |
|---|---|---|---|
| Cloud Run (1 vCPU, 1 GiB, scale to zero) | 180k vCPU-s, 360k GiB-s, 2M requests per month | a brief run holds ~1 vCPU for 1 to 3 minutes | €0 |
| Artifact Registry | 0.5 GB | cleanup keeps the 3 newest images, roughly 1 GB each (crewai and langchain are large) | €0.10 to €0.30 |
| Secret Manager | 6 secret versions, 10k accesses | 1 to 3 versions | €0 |
| Cloud Logging, log-based metrics | 50 GiB logs | a few MB | €0 |
| Cloud Monitoring alerting | | 2 alert conditions | ~€0.20 if alerting is billed on your account |
| GCS guard-state bucket | | one small JSON file | < €0.01 |
| LLM tokens | | cents per run, see the measured table | capped at `daily_spend_cap_usd` ($1/day) |

The worst case is someone hitting the daily spend cap every day, about $30 a
month in LLM tokens. The rate limit (5 runs per IP per hour) and request cap
(100 runs per day) make that unlikely. Lower `daily_spend_cap_usd` if you want
a tighter ceiling, and set `billing_account_id` so Google emails you at 50%,
90% and 100% of the monthly budget.

## Tear it down

```bash
cd infra/terraform && terraform destroy
```
Or delete the whole project: `gcloud projects delete $PROJECT_ID`.
