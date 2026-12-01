# Hands-on exercises

Three tasks to do yourself after reading `docs/LEARNING.md`. Each one touches a
different layer: monitoring, alerting, infrastructure. None of them is done in
the repo, on purpose.

---

## Exercise 1. Add a "repair rate" metric to the dashboard

The Critic sends a report back to the Writer when grounding is low. Every
`research_run` log line already has `"repaired": true/false`. Right now the
Cloud Monitoring dashboard does not show how often repairs happen.

**Goal.** A new dashboard tile, "Repaired runs per hour".

**Hints.**
- Copy the `rejected` metric in `infra/terraform/monitoring.tf`. Change the
  name and the filter to `jsonPayload.status="ok" AND jsonPayload.repaired=true`.
- Add an entry to `local.chart` and its key to `local.chart_order`. A counter
  uses `ALIGN_SUM` and `REDUCE_SUM`, like `rejected`.
- `terraform fmt && terraform validate`, then `terraform plan`. The plan should
  show one metric to create and the dashboard to update in place, nothing else.
- Stretch goal: plot the share of runs repaired instead of the count. Look at
  how the error-rate alert uses `denominator_filter`; dashboards can do the same
  with a `timeSeriesFilterRatio`.

**How to check it worked.**
1. `terraform apply`, then run two or three tasks on the live demo.
2. Logs Explorer: `jsonPayload.event="research_run" AND jsonPayload.repaired=true`
   should list the repaired runs.
3. The new tile shows a bar in the current hour. Log-based metrics only count
   lines written after the metric exists, so older runs will not appear.

---

## Exercise 2. Change an alert threshold and trigger it

**Goal.** See an alert fire, read its incident, and see it close again.

**Hints.**
- The quality alert is the easiest to trigger without breaking anything. Set
  `quality_threshold = 0.99` in `terraform.tfvars` and apply. Almost every run
  scores below 0.99.
- Make sure `alert_email` is set, or watch Monitoring, Alerting, Incidents in
  the console.
- Run two tasks on the demo. The condition looks at the median over an hour,
  so the incident can take a few minutes to open.
- For the error-rate alert, you could break the LLM key on purpose:
  `printf 'broken' | gcloud secrets versions add llm-api-key --data-file=-`,
  deploy a new revision so it reads the new version
  (`gcloud run services update research-pipeline --region europe-west1`), run a
  task, then disable that version with `gcloud secrets versions disable` and
  update again. Do this only if you are comfortable restoring it.
- Put the threshold back to `0.6` when done.

**How to check it worked.**
1. An incident appears under Monitoring, Alerting, with the runbook text from
   `documentation` in `alerts.tf`.
2. You get the email if a channel is set.
3. After the threshold is restored and an hour of normal runs passes, the
   incident closes on its own (`auto_close` is 24 h at most).

Interview angle: be ready to explain why the condition uses the median over an
hour and not each single run, and what you would change for a high-traffic
service (a minimum run count before the alert can fire).

---

## Exercise 3. Run Terraform plan and apply yourself

This is the real deploy. Follow `docs/DEPLOY.md` from step 1. It is listed here
because doing it yourself is how you will be able to answer questions about it.

**Hints.**
- Read the whole `terraform plan` output before applying. For each resource,
  say out loud what it is for. If you can't, find it in `infra/terraform/` and
  read the comment above it.
- Find the five resources you would remove first if you had to cut cost or
  complexity, and say why. (Suggestion: the budget, the dashboard, the two
  alerts, the guard-state bucket. What breaks without each?)
- After apply, change one harmless value, such as `rate_limit_per_ip = 6`,
  and plan again. The plan should show the Cloud Run service updated in place
  with a new revision, nothing created or destroyed.
- Then run `terraform plan` once more without changing anything. It should say
  "No changes". If it wants to change the image, `ignore_changes` is not doing
  its job.

**How to check it worked.**
1. `terraform output service_url` opens the demo, and `/config` shows
   `"demo_mode": true`.
2. `gh run list --workflow "CI/CD"` shows a green deploy run after you merge or
   trigger it.
3. `python scripts/measure.py --base-url <service_url> --runs 5 --label cloud`
   writes `measurements/cloud-*.md`. Those numbers go in the README.
