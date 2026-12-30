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
- `app/routes/research.py` `research_stream` and `run_events`. Since the redesign the events themselves are built in `app/events.py` (Part 2, module 8).
- `app/routes/research.py` `_sse()` formats one event: `event: <name>\ndata: <json>\n\n`.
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
depth and the critic on. The engine stays the visitor's choice since the
redesign, because both engines run on the configured backend. All of it is off unless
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
   in the first stage. Dropping CrewAI would save more, but since the redesign
   the demo offers both engines, so that would mean giving up the comparison.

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
numbers would describe a deployed demo. None exists yet, so the `cloud` row is empty.

**Interview questions.**
1. *What are your p50 and p95 and how did you measure them?* Read them from
   `measurements/cloud-*.md` and say: five sequential runs through the public
   endpoint, nearest-rank percentiles, measured on the date in the file.
2. *What dominates latency?* LLM calls: one planner, one per research question
   (parallel in the cloud), the writer, the critic, and sometimes a repair plus
   a second critique. Web search adds a few seconds.

---

# Part 2. The pipeline itself: modules 0 to 8

Part 1 was about running the pipeline as a service. This part walks through
the pipeline after the redesign, one module per section, in the order a request
passes through them. Each section says what the module does, why it is built
that way, how to read the code, and the answer you would give in an interview.

The design decisions come from the module walkthrough on 2026-12-05 and from
`docs/REDESIGN_PROPOSAL.md`. Numbers in this part are only quoted where a
committed script produced them; the files are in `measurements/`.

All tests run offline. LLMs are replaced by fakes from `tests/fakes.py`
(`scripted_llm` returns replies in order, `routed_llm` answers by prompt text).
HTTP is replaced by `httpx.MockTransport` with saved pages in `tests/fixtures/`.
`tests/conftest.py` blocks real sockets, so a test that reaches the network
fails.

```
topic
  │
Planner ── JSON plan: question, intent, entities, a query per source
  │
  ├─ per question (parallel) ─────────────────────────────────────────┐
  │   Router → search → read pages → coverage check → cited answer    │
  └────────────────────────────────────────────────────────────────────┘
  │
merge ── one source list, citations renumbered
  │
Writer ── summary, findings, analysis, conclusion
  │
Critic ⇄ Repair ── code checks, then judge; flagged sentences fixed
  │
report
```

---

## Module 0. Running the Claude CLI without your own setup

**What it does.** With `LLM_BACKEND=claude`, every LLM call starts the `claude`
command line tool. `claude_isolation_options()` in `app/config.py` starts it
with no user or project settings, no MCP servers, no tools, no hooks, no
auto-memory, no saved session, and a neutral working directory.

**Why.** The CLI normally loads everything in `~/.claude`. During the planner
experiment a reply began by referring to "the factors you specified", text that came
from the developer's personal memory notes.
A personal memory note had reached a generated report. It also made every call
slow and expensive, because the personal setup was sent as context each time.

**How to read the code.** Start at `claude_isolation_options` (the options and
why each is there), then `_isolated_claude_class` (a small subclass that passes
them to the SDK), then `acall`. `acall` is the one place that decides how an
LLM is called: `ainvoke` for HTTP backends, a worker thread for the CLI, with a
lock because two CLI processes started at once fail.

**Measured.** `measurements/cli-isolation-20261205.md`: one call's context went
from 46,488 tokens to 973, tools from 189 to 0, MCP servers from 21 to 0.

**What is left.** The CLI still adds its own short environment block (working
directory, date, the account's email). `--bare` would remove more, but it turns
off subscription login, so it cannot be used.

**Interview answer.** "My local backend was a CLI that loads the developer's
personal configuration. A private memory note leaked into an output, so I
start the CLI with every settings source switched off and measured the context
before and after. It is the same idea as not running CI with your own dotfiles."

---

## Module 1. Planner

**What it does.** One LLM call turns the topic into 3 questions (brief) or 5
(detailed). Each question comes with an intent, its entities, and a search
query for each source.

**Why.** The old planner returned free text, and the whole line, numbering and
markdown included, was sent to every search API. arXiv answers long sentences
with HTTP 400 and GitHub finds nothing for them. The planner already
understands the question, so it can write a keyword query for the APIs and a
sentence for web search in the same call, at no extra cost.

**How to read the code.** `plan_questions` in `app/agents/planner.py` is the
whole flow, top to bottom:
1. Structured output, if the backend supports JSON-schema responses.
2. The prompt with the schema written out key by key (`PLAN_SYSTEM`).
3. `parse_plan_json` validates what matters (a question exists, length) and
   `normalise_item` repairs what does not (a list where a string was expected,
   an unknown intent, `ddg` for `web`).
4. One retry.
5. `parse_numbered_lines` as the last resort. The plan is then marked
   `planner_fallback` and the router works without intents.

**Why validation is loose.** In the benchmark, strict caps on minor fields
rejected replies that were fine. So the code is strict about the two things
that break later steps and trims the rest.

**Interview answer.** "I ask the model for a typed plan and treat its reply as
untrusted input. There are four levels: provider schema, schema in the prompt,
repair plus one retry, and a plain-text parser. Each level is tested with a
reply that makes the previous one fail."

---

## Module 2. Router

**What it does.** For each question it picks at most 3 of the 5 sources and
records why. No LLM call.

**Why fusion.** Two signals exist. The planner's intent ("paper") maps to an
ordered source list through `INTENT_TABLE`. The words of the question match
keyword lists per source. Either alone was worse in the design-time test: the
intent table picks sources that return nothing, and keywords alone miss
questions that are phrased unusually. So the table gives a prior (1.0, 0.7, 0.5
by rank), the keyword score is added, and a source needs a total of 1.0.
Web search is always in.

**How to read the code.** `route()` in `app/tools/router.py`. Then
`keyword_scores`: words are stemmed (`benchmarks` matches `benchmark`),
compared with `difflib` at 0.88 so one typo still matches, and expanded through
a short synonym list. A word from the question counts 1.0, a word that is only
in the topic counts 0.3, so one topic word cannot pull a source into every
question. `build_queries` picks the query form per source and caps its length.

**When the plan has no intents** the same function runs on keywords alone.

**Interview answer.** "Routing is a scoring function, not a model call. It
combines a prior from the question's intent with keyword evidence, and every
choice comes with a reason string the UI shows. Because it is plain code, each
rule has a test."

---

## Module 3. Researcher and search

**What it does.** For one question: route, search each source with its own
query, read the pages, check coverage, and ask the LLM for an answer that cites
the numbered results.

**What changed and why.**
- A source that returns nothing is retried once with a shorter query
  (`search_with_retry` in `app/tools/sources.py`).
- If fewer than 2 of the passages mention the question's entities, the next
  best source is searched too (`next_source`). This is the coverage check.
- With no results at all there is no LLM call. The old code asked anyway, and
  the model answered from memory with citations to nothing. The question now
  appears in `failed_questions`.
- The report's source list contains only results the model was shown. Before,
  a third of the listed sources had never been read by a model.

**How to read the code.** `research_question` in `app/agents/researcher.py`,
then `merge_question_results`, which builds one source list for the report and
renumbers each answer's `[1] [2]` to positions in that list.

**A finding about the web search.** The `ddgs` package is a metasearch. It
queries several engines in random order, and its Wikipedia backend fails with
the region setting used here. One retry is in place (`WEB_SEARCH_ATTEMPTS`).
Results for the same query differ between runs, which is one reason single
runs are noisy.

**Interview answer.** "The researcher may only cite what it was shown, and the
code enforces that by building the source list from the prompt itself. If the
search finds nothing, the pipeline says so instead of letting the model fill
the gap."

---

## Module 4. Evidence: `app/evidence/`

**What it does.** Turns a search result into text you can check a claim
against. Five small files:

| File | Job |
|---|---|
| `fetch.py` | Get the page: SSRF guard, robots.txt, 3 s per request and 10 s per page, 2 MB cap, 2 requests per host at once, SQLite cache for a day |
| `extract.py` | HTML to text with trafilatura, readability-lxml if that returns too little, PyMuPDF for PDFs |
| `chunk.py` | Split by heading into passages of about 500 characters that keep URL, heading and character offsets |
| `rank.py` | BM25 score of each passage against the question |
| `gather.py` | Choose the access method per source and attach the top passages to each result |

**Why.** The critic was comparing claims with 150 to 240 character snippets.
Most true claims cannot be confirmed from that, which is the main reason
grounding sat near 0.59 in the baseline. With page passages the comparison has
something to work with.

**Access method per source.** Wikipedia uses the extracts API, GitHub the
README API, arXiv the abstract plus the PDF for the top results, everything
else is fetched and parsed. A page that needs JavaScript or a login is skipped
and its snippet kept. There is no headless browser in the image.

**The SSRF guard.** The service fetches URLs that come from search results, so
a result could point at `http://169.254.169.254/` or `localhost`. `fetch.py`
resolves the host and refuses private, loopback and link-local addresses, and
follows redirects by hand so each hop is checked.

**How to read the code.** `gather_evidence` in `gather.py` first, then
`Fetcher.fetch`. The tests in `tests/test_evidence.py` are a good map: each
rule (robots, size cap, cache, private address) has one test.

**Known limit.** Many arXiv PDFs are larger than 2 MB and are skipped; the
abstract is used then.

**Interview answer.** "Verification is only as good as the evidence, so I
fetch and chunk the pages before checking claims. BM25 picks the passages,
because the question and the page share vocabulary and it needs no model. The
fetcher treats URLs as untrusted and blocks private addresses."

---

## Module 5. Writer

**What it does.** Turns the answers into the report. The reply is a JSON
object with `summary`, `key_findings`, `analysis` and `conclusion`.
`compose_report` builds the Markdown from it.

**Why.** Summary and findings used to be scraped out of Markdown with regexes,
which broke whenever the model changed a heading. The writer also never saw
the depth setting, so "detailed" and "brief" gave the same length. And a reply
cut off at the token cap passed as a finished report.

**How to read the code.** `write_report` in `app/agents/writer.py`, then
`result_from_reply`. Watch the three flags: `writer_truncated` (the provider
reported `finish_reason: length`; `salvage_fields` keeps the complete fields),
`writer_unstructured` (the reply was not JSON and is used as Markdown), and
`no_research_notes` (nothing to write from, so no LLM call).

**Interview answer.** "The writer returns fields, not a document, so nothing
downstream parses prose. I also check the finish reason of every long call,
because a truncated answer looks valid unless you ask the API why it stopped."

---

## Module 6. Critic, verification and repair

**What it does.** Scores how much of the report its sources back, and fixes
what they do not.

**Claims.** `extract_claims` takes every sentence in Key Findings and Detailed
Analysis. A sentence with no citation is a claim with verdict `no_citation`
and score 0. The old critic only looked at cited sentences, so a report with
no citations at all scored 1.0.

**The cascade** (`critique` in `app/agents/critic.py`, checks in
`app/agents/verify.py`). Cheapest first, stop at the first clear answer:

| Step | Check | Cost |
|---|---|---|
| 0 | The citation points at a source that exists | code |
| 1 | The sentence's wording is in the source text (`best_quote`, token overlap) | code |
| 2 | Every number and name in the sentence is in that quote, and not just one of the two is negated | code |
| 3 | Local NLI model. Not built: `nli_verdict` returns `None` | hook |
| 4 | LLM judge, for what is still open | 1 call |

The judge must return a quote. `quote_in_evidence` checks that the quote is in
the source, and a "supported" without a real quote is downgraded. That closes
the hole where a judge agrees with a claim because it sounds right.

**The missing "not".** Step 1 asks how many of the sentence's content words are
in the source. Take the sentence "The method boosts accuracy on long documents"
and the source "The method does not boost accuracy on long documents". All of
its words are there, so code marked it supported and the judge never saw it.
The other way round, with the "not" only in the report, 5 of 6 words match. That
is 83%, still over the 75% cut-off.

The fix is one more condition in `check_in_code`. `is_negated` looks for words
like "not", "never", "without" and "n't" in the sentence and in the quote. If
only one of them has a negation, code returns `None` and the judge decides.
Code does not say "unsupported", because the "not" can belong to another part
of the source sentence, as in "It boosts accuracy and does not need a GPU".
Phrases like "not only" do not count as a negation. If the judge's reply cannot
be read, the sentence becomes `unverified` and the run gets no score. If the
call itself fails, the run ends with an error.

Two gaps remain. When both sides contain a negation, code treats them as equal,
even if they negate different things. Swapped names also pass, because "Berlin
beat Hamburg" and "Hamburg beat Berlin" have the same words. Exercise 13 is
about that one.

**Interview question.** "Your word check passed a sentence that says the
opposite of its source. Why not just mark those unsupported?" Answer: "Finding
a 'not' is easy, knowing what it refers to is not. Code only settles clear
cases. A one-sided negation is unclear, so it goes to the judge. That costs
some judge tokens, and a wrong 'supported' costs more."

**Corroboration.** For key findings, `corroboration` counts the distinct
domains whose text contains the claim's numbers and names. One domain gets the
label "single source".

**Repair.** `repair_report` sends each flagged sentence with its source text
and gets back `rewrite` or `delete` per sentence. `apply_edits` rejects a
rewrite that adds or drops a citation and turns it into a delete. The old
repair rewrote the whole report, which cost about 1,700 output tokens and
could introduce new unsupported sentences in parts that had been fine.

**The loop.** `decide_repair` is the one place that says whether to go round
again: score under 0.75, something to fix, fewer than 2 rounds done, the last
round changed something, and enough token budget left. On the re-check,
sentences that did not change keep their verdict.

**A failed critic is not a zero.** If the judge's reply cannot be read twice,
the result is `status: critic_failed` with `score: null`, and the monitoring
ignores it instead of counting a 0.

**Thresholds are not tuned.** 0.75, the overlap cut-offs in `verify.py`, and
the weights (`partial` = 0.5) are first guesses. The plan is to tune them on a
set of 50 hand-labelled claims, which does not exist yet.

**Interview answer.** "I verify claims the cheapest way that gives a clear
answer. Most are settled by string and number matching against the fetched
text, and only the unclear ones go to a judge model, which has to quote its
evidence. I check that quote in code. Repair works on single sentences so it
cannot damage text that already passed."

---

## Module 7. The LangGraph engine

**What it does.** `app/graph/pipeline.py` wires the steps into a graph:

```
planner ──Send per question──▶ research_question (N runs, parallel)
                                        │
                                   researcher (merge)
                                        │
                                     writer
                                        │
                                     critic ◀── writer_repair
                                        │            ▲
                                   needs_repair ─────┘
                                        │
                                       END
```

**`Send`.** `fan_out` returns one `Send("research_question", payload)` per
planned question. LangGraph runs them in parallel, each with its own small
payload instead of the whole state. Each run appends to `question_results`,
which is declared as `Annotated[list[dict], operator.add]` in `PipelineState`.
That annotation is a reducer: it tells LangGraph to add the lists together
when several runs write the same key at once. Without it the parallel writes
would conflict.

**Why one node per question.** Before, one researcher node did everything in
an `asyncio.gather`. It worked, but a trace showed one long step, and the UI
could not show progress per question.

**The loop.** `writer_repair` has an edge back to `critic`. The conditional
edge after `critic` reads `repair_decision`, which `decide_repair` wrote. The
graph cannot loop forever because that function counts rounds.

**Cancellation.** Nodes are `async` and call the model with `ainvoke` on HTTP
backends. When the browser disconnects, the request task is cancelled and the
HTTP call with it. The Claude CLI is a subprocess run in a thread and cannot
be cancelled that way, so `to_thread` is used only there.

**How to read the code.** `build_graph` (20 lines) shows the whole shape.
`langgraph_updates` is the engine's output: `(node, delta)` pairs.

**Interview answer.** "Fan-out uses LangGraph's Send API with a reducer on the
results key, so each question is a separate, traceable node run. The quality
loop is a conditional edge whose decision function owns every stop condition."

---

## Module 8. The CrewAI engine and the shared event stream

**What it does.** `app/crew/pipeline.py` runs the same pipeline with the
planner and the writer as CrewAI Agents and Tasks. Research and the critic are
the shared functions from modules 3 and 6.

**The bridge.** CrewAI wants an `LLM`. Given a model name string it calls the
provider through LiteLLM, which needs its own key. `LangChainCrewLLM` in
`app/crew/llm.py` wraps whatever chat model `app.config` returns instead. The
old bridge was hard-wired to the Claude CLI, so the crew engine could not run
in the cloud and its traces said "claude-sonnet" whatever model ran. Labels
now come from `worker_model_label()` and `planner_model_label()`.

**One event stream.** Both engines are async generators of `(node, delta)`:
`langgraph_updates` and `crew_updates`. `app/events.py` turns those into the
events the browser gets. The route (`run_events` in `app/routes/research.py`)
picks the engine and adds `start`, the deadline and `error`. Before, the route
held a 146-line copy of the crew pipeline, and the two copies had drifted.

**The contract test.** `test_both_engines_emit_the_same_event_sequence_and_report`
in `tests/test_engines.py` runs both engines on the same fakes and compares
event names, the keys of each payload, and the final report. If someone adds
an event to one engine only, this test fails.

**What CrewAI adds here, honestly.** Role, goal and backstory prompts around
the same task text, and CrewAI's own agent loop. It does not make this
pipeline better. It is in the repo to show the same design on a second
framework and to compare them on equal inputs.

**Known limit.** `Crew.kickoff` is synchronous and runs in a thread, so a
cancelled request does not stop a crew LLM call that is already in flight.

**Interview answer.** "Both orchestrators emit the same step updates and one
module maps updates to client events, so the API contract lives in one place
and a test compares the two engines event by event. The CrewAI model bridge
wraps our configured LangChain model, which keeps token accounting and the
budget in force."

---

## Cross-cutting: limits that protect a public demo

Three small pieces from the review's pre-deploy list:

- **LLM timeout.** `LLM_TIMEOUT_S` (60) and `LLM_MAX_RETRIES` (1) on the HTTP
  client in `app/config.py`. The library default was 10 minutes.
- **Run deadline.** `RUN_DEADLINE_S` (300) around the whole run in
  `app/routes/research.py`. A stuck run frees its concurrency slot.
- **Usage fallback.** If a provider reports no token usage, `UsageCallback` in
  `app/usage.py` estimates it from text length (4 characters per token) and
  logs a warning. Without this, such a provider would make every run look free
  and the spend cap would never trip.

---

## How the search step is measured

`python -m eval.search_eval` runs the planner, router and search on 8 topics
that were not used while designing them (4 easy, 4 hard). A judge model rates
every result for its question from title and snippet, shuffled, without source
names. The metrics are coverage (questions with at least one useful result),
useful results per question, relevance, and searches per question. The result
files in `measurements/` record the commit they ran on. One run per topic means
a few points of difference are noise.
