# Learning walkthrough: from agent pipeline to monitored cloud service

This walks through how the research pipeline became a public, monitored service
on Google Cloud Run. Read it in order. Each step matches one or two commits on
the `axon011/deploy-monitored-cloud-demo` branch, so you can run
`git show <commit>` and see the whole change for that step.

Each step covers what it is, why it is needed, the key code, how to run it
locally, what can go wrong, and two interview questions with short answers.

Line numbers point at the branch as of the pull request. If they drift, search
for the function name.

```
browser ── POST /research/stream ──▶ Cloud Run (FastAPI, 0..1 instance)
                                       │  guards: rate limit, caps, token budget
                                       │  pipeline: Planner → Researcher → Writer → Critic
                                       │  per run: one JSON log line + /metrics + Langfuse score
                                       ▼
                          Cloud Logging ──▶ log-based metrics ──▶ dashboard + 2 alert policies
GitHub main ──▶ Actions (test, terraform validate, build) ──OIDC──▶ Artifact Registry ──▶ Cloud Run
Terraform ──▶ all of the above, plus secrets, service accounts, budget
```

---

## Step 1. The service: FastAPI with Server-Sent Events

**What.** `POST /research/stream` runs the LangGraph pipeline and streams one
SSE event per stage (`start`, `stage`, `plan`, `routing`, `sources`,
`critique`, `complete`, then `metrics`). The demo page at `/` reads that stream
and fills in the panels as they arrive.

**Why.** A brief run takes one to four minutes. A plain request/response would
look frozen. SSE is one-way, plain HTTP and needs no WebSocket support, so
Cloud Run serves it as is.

**Key code.**
- `app/routes/research.py:176` `research_stream`, and the inner `event_generator` that turns LangGraph `astream` updates into SSE lines.
- `app/routes/research.py:163` `_sse()` formats one event: `event: <name>\ndata: <json>\n\n`.
- `app/static/index.html`, function `runResearch` reads the stream with `fetch` + `getReader()` (EventSource can't POST).

**Run it.**
```bash
pip install -r requirements.txt
LLM_BACKEND=claude uvicorn app.main:app --port 8000     # uses your Claude CLI login
curl -N -X POST localhost:8000/research/stream -H 'Content-Type: application/json' -d '{"topic":"What is GraphRAG?","depth":"brief"}'
```

**What can go wrong.** A proxy buffering the response (we send
`X-Accel-Buffering: no`). A request timeout shorter than the run (Cloud Run is
set to 600 s in `infra/terraform/main.tf`). The client disconnecting
mid-run, which Step 4 handles.

**Interview questions.**
1. *Why SSE and not WebSockets?* The data flows one way, server to browser. SSE
   is plain HTTP, works through proxies and Cloud Run without extra setup, and
   the browser parses it with a few lines of code.
2. *How do you stream from a LangGraph graph?* `graph.astream(state,
   stream_mode="updates")` yields `{node_name: state_delta}` after each node.
   Each delta becomes one or more SSE events.

---

## Step 2. Counting tokens and cost per request

Commit `67b6d78`.

**What.** A LangChain callback (`UsageCallback`) adds each LLM call's token
counts to a `RunUsage` object for the current request. Cost is
tokens × price per million, or the provider's own number when it reports one.

**Why.** You can't cap spend or show cost per run without counting it. Doing it
in a callback means no agent code had to change.

**Key code.**
- `app/usage.py:90` the `ContextVar` that holds the current request's `RunUsage`.
- `app/usage.py:104` `extract_usage()` reads both response shapes this repo sees (OpenAI-style `usage_metadata`, Claude CLI `generation_info.usage`).
- `app/usage.py:136` `UsageCallback`. Note `raise_error = True` at line 141. Without it LangChain logs and swallows exceptions from callbacks, and the budget check would do nothing.
- `app/config.py:46` every OpenAI-compatible client gets the callback and `max_tokens`.

**Run it.** `pytest tests/test_usage.py -v`. The test
`test_usage_reaches_gathered_tasks_and_worker_threads` shows the ContextVar
reaching code that runs in `asyncio.gather` tasks and `asyncio.to_thread`
threads.

**What can go wrong.** A provider that returns no usage (cost reads as 0).
Prices that are out of date (the cost and the spend cap are both wrong).
Creating a new `RunUsage` inside a task instead of before it (the parent never
sees the counts).

**Interview questions.**
1. *Why a ContextVar and not a global?* Two requests run at the same time on one
   event loop. A ContextVar gives each request its own value, and asyncio copies
   the context into every task and `to_thread` call, so parallel researcher
   calls all add to the same request's object.
2. *How would you stop one request from burning the budget?* Check the running
   total before each LLM call and raise once it passes the per-request budget.
   That is `RunUsage.check_budget()` called from `on_chat_model_start`.

---

## Step 3. Abuse and cost guards

Commits `25106bf` and `60b8854`.

**What.** Before a run starts, `Guards.admit()` checks four things in order:
in-flight runs (max 2), the per-IP sliding window (5 per hour), the daily
request cap (100) and the daily spend cap ($1). `Guards.clamp()` forces brief
depth, the LangGraph engine and the critic on. All of it is off unless
`DEMO_MODE=true`.

**Why.** A public URL that calls a paid LLM is an open wallet. Each guard stops
a different failure: one visitor looping, many visitors at once, a slow day of
steady traffic, or one request that runs long.

**Key code.**
- `app/guards.py:110` `client_ip()` takes the **rightmost** `X-Forwarded-For` entry. Cloud Run appends the real client IP at the end. Anything to its left was sent by the client and can be faked.
- `app/guards.py:120` `SlidingWindowLimiter`: a deque of timestamps per IP.
- `app/guards.py:189` `DailyBudget`, with `_restore` (line 216) and `_persist` (line 227) saving the counters to GCS.
- `app/guards.py:321` `Guards.admit()`: on rejection it gives the concurrency slot back.
- `app/routes/research.py:19` `_admit()` turns a rejection into HTTP 429 with `Retry-After`.

**Run it.**
```bash
pytest tests/test_guards.py tests/test_api.py -v
DEMO_MODE=true RATE_LIMIT_PER_IP=1 LLM_BACKEND=claude uvicorn app.main:app --port 8000
# second POST within the hour returns 429
```

**What can go wrong.** In-memory counters reset when Cloud Run scales to zero
(about 15 minutes idle). That would hand out a fresh $1 after every quiet
spell, which is why the daily counters persist to a GCS object. The per-IP
limiter still resets, which is acceptable. With more than one instance the
counters would disagree; the code has a `shortcut:` marker that says when to
move to Redis.

**Interview questions.**
1. *Why rightmost X-Forwarded-For?* Each proxy appends the address it saw. The
   client can put anything in the header before it reaches Google's front end,
   so only the entry Google added is trustworthy. Behind an extra load balancer
   you skip one more hop (`TRUSTED_PROXY_HOPS`).
2. *Token bucket or sliding window?* A sliding window of timestamps is exact
   and simple at 5 requests per hour. A token bucket uses constant memory and
   allows bursts, which matters at thousands of requests per second, not here.

---

## Step 4. Recording every run

Commits `d89426a` and `93282df`.

**What.** Each run ends in exactly one `RunRecord` with status `ok`, `error`,
`rejected` or `aborted`, latency, tokens, cost and the critic's score. It goes
to three places: a JSON line on stdout, an in-memory window behind `/metrics`
and `/monitor`, and a score on the Langfuse trace.

**Why.** Monitoring means you can answer "is it up, is it fast, what does it
cost, is it any good" without guessing. The critic's citation-grounding score
is the quality signal. It was already computed for every run; now it is
recorded.

**Key code.**
- `app/routes/research.py:133` `_monitored_stream` wraps the SSE generator. The `finally` block records `aborted` when the browser disconnects.
- `app/routes/research.py:54` `_finish()` is the one place that releases the guard slot, adds the spend and records the run.
- `app/monitoring.py:31` `RunRecord`, `app/monitoring.py:121` `emit_log()` (the line Cloud Logging parses).
- `app/monitoring.py:76` `MetricsStore.snapshot()` computes p50/p95 with nearest rank.
- `app/observability.py` `score_current_trace()`. The old helpers called methods that Langfuse v4 removed, so outputs were silently dropped.

**Run it.** Start the server, run one task from the page, then open
`localhost:8000/monitor` and `localhost:8000/metrics`. The server terminal shows
the `research_run` JSON line.

**What can go wrong.** Recording twice (guarded by the `finished` flag).
Leaking provider errors to the public page (`_public_error` hides them in demo
mode). Mixing rejected runs into the error rate (the snapshot leaves them out).

**Interview questions.**
1. *Why write JSON to stdout instead of calling a metrics API?* Cloud Run ships
   stdout to Cloud Logging for free and parses JSON into fields. Log-based
   metrics then turn fields into time series. The app has no monitoring SDK
   and no extra network call per request.
2. *What is your quality metric and why trust it?* The Critic asks an LLM
   whether each cited snippet supports its sentence and scores the share of
   supported claims. It is an LLM judge, so it is noisy per run. Its median
   over an hour is useful for spotting a drop, not for grading one report.

---

## Step 5. The container

Commit `8d9856e`.

**What.** `Dockerfile` installs the requirements, copies `app/`, switches to a
non-root user and starts uvicorn on `$PORT`.

**Why.** Cloud Run runs containers and tells them which port to use through the
`PORT` variable (8080 by default). A non-root user limits what a bug in the app
can do inside the container.

**Key code.** `Dockerfile:19` (`USER appuser`), `Dockerfile:26` (the
`sh -c "exec uvicorn ... --port ${PORT}"` form so the variable expands and
uvicorn gets the shutdown signal directly).

**Run it.**
```bash
docker build -t research-pipeline .
docker run -p 8080:8080 -e LLM_API_KEY=... -e LLM_MODEL=... -e LLM_BASE_URL=... research-pipeline
```

**What can go wrong.** Hardcoding the port. Using the exec-form `CMD ["uvicorn", ... "$PORT"]`,
where `$PORT` is never expanded. A healthcheck that calls `curl` on an image
without curl (the old compose file did this).

**Interview questions.**
1. *Why `exec` in the shell form?* Without it the shell is PID 1 and may not
   pass SIGTERM to uvicorn, so Cloud Run waits and then kills it hard.
2. *How would you make the image smaller?* Multi-stage build with wheels built
   in the first stage, and dropping CrewAI and the Claude CLI bridge from the
   cloud image because the demo only uses the LangGraph engine.

---

## Step 6. Infrastructure as code with Terraform

Commits `5abd6ab` and `60b8854`.

**What.** `infra/terraform/` describes everything the service needs: APIs,
an image registry with a cleanup policy, Secret Manager secrets, a runtime
service account, the Cloud Run service, a public invoker binding and the
guard-state bucket.

**Why.** You can read, review, recreate and delete the whole setup with one
command. Nobody has to remember which console buttons were clicked.

**Key code.**
- `infra/terraform/main.tf:152` the Cloud Run service. `scaling` at line 164 (min 0, max 1). Secrets come in as env vars at line 201 (`secret_key_ref`), so the key never appears in Terraform.
- `infra/terraform/main.tf:222` `ignore_changes` on the image. CI deploys new images; without this, the next `terraform apply` would roll back to the placeholder.
- `infra/terraform/main.tf:106` the runtime service account. It can read its own secrets and the guard-state bucket, nothing else.

**Run it.**
```bash
cd infra/terraform
terraform init -backend=false && terraform validate     # no cloud account needed
terraform plan                                           # needs gcloud login and a project
```

**What can go wrong.** Applying the service before the secret has a value (the
revision fails to start; `docs/DEPLOY.md` step 5 creates the secret first).
Putting secret values in `.tfvars` (they would end up in the state file in
plain text). Two people applying from two laptops with local state.

**Interview questions.**
1. *Where do secrets live and who can read them?* In Secret Manager. Terraform
   creates the empty secret and grants `secretAccessor` to the runtime service
   account only. The value is added with `gcloud secrets versions add`, so it
   is never in Terraform state or git.
2. *Why max 1 instance?* It caps compute cost, and it keeps the in-process
   rate limiter consistent. With more instances I would move the counters to
   Redis.

---

## Step 7. CI/CD without stored keys

Commits `326c21c` and `8e1eb02`.

**What.** `.github/workflows/ci.yml` runs tests, `terraform fmt` and
`validate`, and a container build with a health check on every PR. On `main`
it builds, pushes to Artifact Registry and deploys to Cloud Run.

**Why.** Every merge reaches production the same way, and a broken test stops
it. Workload Identity Federation means there is no long-lived JSON key to leak.

**Key code.**
- `.github/workflows/ci.yml:73` `id-token: write` lets the job ask GitHub for an OIDC token.
- `.github/workflows/ci.yml:82` `google-github-actions/auth` swaps that token for short-lived GCP credentials.
- `infra/terraform/github_oidc.tf:22` `attribute_condition` only accepts tokens from `main` of this repo. A fork or a PR branch gets nothing.
- `infra/terraform/github_oidc.tf:49` the deployer has `run.developer`: it can deploy revisions but can't change who may call the service.

**Run it.** Open a PR and watch the checks: `gh pr checks --watch`.

**What can go wrong.** The deploy job runs before the GCP setup exists. It is
skipped until the `GCP_PROJECT_ID` repo variable is set, so `main` stays green.
Missing `iam.serviceAccountUser` on the runtime account makes the deploy fail
with "Permission iam.serviceaccounts.actAs denied".

**Interview questions.**
1. *How does GitHub Actions authenticate to GCP without a key?* GitHub signs a
   short-lived OIDC token that says which repo and branch the job runs for. GCP
   trusts GitHub's issuer, checks the condition (repo and branch), and returns
   a token for the deployer service account that lasts about an hour.
2. *What stops a malicious PR from deploying?* The provider condition only
   matches `refs/heads/main`, and PRs from forks don't get `id-token: write`.

---

## Step 8. Metrics and a dashboard in Cloud Monitoring

Commit `c12f766`.

**What.** Six log-based metrics read the `research_run` log lines: runs by
status, rejections, and distributions of latency, cost, tokens and critic
score. A dashboard plots them per hour.

**Why.** The `/monitor` page empties on every cold start. Cloud Monitoring keeps
history and runs alerts.

**Key code.**
- `infra/terraform/monitoring.tf:16` the run counter with a `status` label extracted from `jsonPayload.status`.
- `infra/terraform/monitoring.tf:49` the latency distribution with `value_extractor = "EXTRACT(jsonPayload.latency_s)"` and exponential buckets.
- `infra/terraform/monitoring.tf:148` the dashboard, built from a small `local.chart` table.
- `tests/test_monitoring.py::test_log_line_has_fields_the_log_based_metrics_extract` fails if someone renames a field the metrics depend on.

**Run it.** After deploy: Cloud Console, Monitoring, Dashboards, "Research
pipeline". Or Logs Explorer with `jsonPayload.event="research_run"`.

**What can go wrong.** Renaming a JSON field breaks the metric with no error
(the test above catches it). Log-based metrics only count from the moment they
exist, so they have no history before `terraform apply`.

**Interview questions.**
1. *Why a distribution metric for latency?* It keeps bucket counts, so you can
   ask for p50 and p95 later. An average hides the slow tail.
2. *Counter vs distribution?* A counter counts matching log lines. A
   distribution extracts a number from each line and buckets it.

---

## Step 9. Alerts

Commit `b41038d`.

**What.** Two alert policies. Error rate: failed runs divided by all runs over
an hour, above 20%. Quality: median critic score over an hour, below 0.5. An
optional billing budget emails at 50%, 90% and 100%.

**Why.** Nobody watches a dashboard all day. Alerts tell you when to look.

**Key code.**
- `infra/terraform/alerts.tf:18` error rate as a ratio: `filter` is the error count, `denominator_filter` (line 31) all runs.
- `infra/terraform/alerts.tf:64` quality with `ALIGN_PERCENTILE_50`.
- Each policy has `documentation` text that tells the person on call where to look first.

**Run it.** See `docs/EXERCISES.md`, exercise 2, to trigger one on purpose.

**What can go wrong.** With little traffic, one failed run out of two is 50%
and fires the alert. That is acceptable for a demo; with real traffic you would
add a minimum run count. Alerts with no notification channel only open an
incident in the console.

**Interview questions.**
1. *Why alert on a rate and not a count?* Five errors means something different
   at 10 runs than at 1,000. The ratio stays meaningful as traffic changes.
2. *What would you alert on next?* p95 latency above a threshold, and the
   guard rejection count, which would show abuse or a cap set too low.

---

## Step 10. Measuring for real

**What.** `scripts/measure.py` sends real requests through `/research/stream`,
reads each run's final `metrics` event and writes a JSON file and a markdown
table to `measurements/`.

**Why.** Numbers in a README should come from runs, with the command that
produced them, so anyone can repeat them.

**Run it.**
```bash
python scripts/measure.py --base-url http://localhost:8000 --runs 5 --label local
python scripts/measure.py --base-url https://<service>.run.app --runs 5 --label cloud
```

**What can go wrong.** Measuring a different setup than the one you describe.
The local numbers in this repo use the Claude CLI backend: each call carries the
CLI's own large system prompt and the researcher runs one question at a time,
so latency and tokens are much higher than in the cloud. Only the `cloud`
numbers describe the deployed demo.

**Interview questions.**
1. *What are your p50 and p95 and how did you measure them?* Read them from
   `measurements/cloud-*.md` and say: five sequential runs through the public
   endpoint, nearest-rank percentiles, measured on the date in the file.
2. *What dominates latency?* LLM calls: one planner, one per research question
   (parallel in the cloud), the writer, the critic, and sometimes a repair plus
   a second critique. Web search adds a few seconds.
