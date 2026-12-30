# Multi-Agent Research & Report Pipeline

> **Stack:** LangGraph · CrewAI · FastAPI · Pydantic · Langfuse · Docker · GitHub Actions · Google Cloud Run · Terraform · Cloud Monitoring
> **Status:** runs locally only. It has not been deployed anywhere, and there is no public URL. The Cloud Run setup in `infra/` and `docs/DEPLOY.md` is written but never applied. This is a portfolio project, not a production service ([known limits](#known-limits)).

A research pipeline with four roles (Planner, Researcher, Writer, Critic)
that runs on two engines you can pick per request: a LangGraph state graph
and a CrewAI crew. You give it a topic. It plans 3 to 5 questions, picks
sources for each one, reads the pages it found, writes a cited report, and
then checks every sentence of that report against the text it cites. Sentences
that fail the check are rewritten or deleted one at a time.

Sources are arXiv, Wikipedia, GitHub, Hacker News and a web metasearch. The
service is FastAPI with Server-Sent Events, packaged with Docker, tested in
GitHub Actions, and has Terraform for Google Cloud Run that has not been
applied. To try it, run it locally with the quickstart below.

---

## What each part does

- **Planner** (`app/agents/planner.py`). One LLM call returns a JSON list.
  Each question carries an intent (paper, code, docs, news, ...), its key
  entities, and one search query per source: a full sentence for web search,
  a few keywords for the APIs. Brief depth gets 3 questions, detailed gets 5.
  On an OpenAI-compatible backend the planner asks for the provider's
  JSON-schema output first. If a reply does not parse, small schema drift is
  repaired, the call is retried once, and the last resort reads numbered
  lines.
- **Router** (`app/tools/router.py`). Plain code, no LLM call. An intent table
  gives each source a prior and a keyword score is added on top (stemmed,
  typo-tolerant, with a short synonym list). Web search is always included and
  a question gets at most 3 sources. The UI shows the reason for each pick.
- **Researcher** (`app/agents/researcher.py`). Searches each source with its
  own query, then answers the question from what came back. A question with no
  search results gets no LLM call and is reported as unanswered. The source
  list of the report holds only results the model was shown.
- **Evidence** (`app/evidence/`). Search snippets are a sentence or two,
  too short to check a claim against. This package fetches the pages
  (robots.txt respected, 3 s timeout, 2 MB cap, a day's cache), extracts the
  text (trafilatura, readability-lxml as fallback, PyMuPDF for PDFs), splits
  it by heading into passages of about 500 characters, and ranks them against
  the question with BM25. Wikipedia, GitHub READMEs and arXiv go through their
  APIs. A page that cannot be read keeps its snippet.
- **Writer** (`app/agents/writer.py`). Returns summary, key findings, analysis
  and conclusion as separate fields, with a word target per depth (about 450
  words brief, 900 detailed). A reply cut off at the token cap is flagged
  `writer_truncated` instead of passing as a finished report.
- **Critic** (`app/agents/critic.py`, `app/agents/verify.py`). Every sentence
  in the findings and the analysis counts as a claim, cited or not. Checks run
  cheapest first: does the cited source exist, is the sentence's wording in the
  source text, are its numbers and names there. If only one of the two has a
  negation such as "not", code does not pass it. Only what code cannot settle
  goes to an LLM judge, and a "supported" verdict from the judge counts only
  if the quote it gives is really in the source. A sentence with no citation
  scores zero. Key findings backed by one domain are labelled "single source".
- **Repair.** When the score is under 0.75, the flagged sentences (unsupported
  and partial) go back to the LLM one by one with their source text. It may
  rewrite or delete each. The critic then re-checks, and only the changed
  sentences cost anything. The loop stops after 2 rounds, when a round changes
  nothing, or when the request's token budget is nearly spent.
- **Two engines, one event stream.** Both engines produce the same list of
  step updates, and `app/events.py` turns them into the events the browser
  receives. `tests/test_engines.py` runs both with fake models and compares
  the event sequences. In LangGraph each research question is its own node
  run (`Send`). In CrewAI the planner and the writer are Agents with Tasks,
  and the bridge in `app/crew/llm.py` wraps whatever model the app is
  configured with, so the crew engine also runs in the cloud.
- **Local runs without a paid key.** `LLM_BACKEND=claude` sends every call
  through a logged-in Claude CLI. The CLI is started without your own
  settings, hooks, plugins, MCP servers and memory (`claude_isolation_options`
  in `app/config.py`). Without that, text from the local user's own notes can
  end up inside a generated report.
- **Tracing.** Agents and LLM calls are wrapped in Langfuse spans when
  `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` are set, and do nothing
  otherwise (`app/observability.py`).

What the checks can and cannot tell you: a "supported" verdict means the
sentence's wording, numbers and names appear in the cited text, or a judge
quoted a real passage for it. It does not mean the source is right.

## Architecture

```
 POST /research/stream     engine: langgraph | crew
          │
      Planner            1 LLM call: questions + intent + a query per source
          │
          ├── question 1 ─┐
          ├── question 2 ─┤  each: Router (code) → search 1-3 sources
          └── question N ─┘        → read pages (app/evidence) → coverage check
          │                        → 1 LLM call: cited answer
      merge              one source list, citations renumbered
          │
      Writer             1 LLM call: summary, findings, analysis, conclusion
          │
      Critic  ◀────────┐ checks in code first, LLM judge for the rest
          │            │
     score < 0.75 ? ─ Repair   flagged sentences only, at most 2 rounds
          │
      report + sources + per-claim verdicts, streamed as SSE
```

## Quickstart (local)

```bash
git clone https://github.com/axon011/multi-agent-pipeline
cd multi-agent-pipeline
pip install -r requirements.txt

# .env: pick ONE of the two configurations below

# (A) GLM-5-turbo via Z.ai: cheapest, requires top-up at z.ai
LLM_API_KEY=...
LLM_BASE_URL=https://api.z.ai/api/coding/paas/v4
LLM_MODEL=glm-5-turbo
LLM_BACKEND=glm                                # default

# (B) Claude via subscription (local only, needs the `claude` CLI logged in)
LLM_BACKEND=claude

# Optional: Langfuse tracing (does nothing if unset)
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com

# run
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000/`.

Or with Docker (option A only, because the container has no Claude CLI):

```bash
docker compose up --build        # reads .env, serves http://localhost:8000/
```

Tests (no network or paid key needed, everything uses fake models):

```bash
pytest
```

There are 201 tests. CI passes them all. On a local run with a newer
`claude_agent_sdk` than CI uses, 200 passed and
`tests/test_config.py::test_isolation_reaches_the_cli_command_line` failed,
because that test inspects the command line the SDK builds and the expected
flags were missing. The test is SDK-version sensitive and that is not fixed.

The OpenAI-compatible variables work for any provider with that API
shape: GLM, OpenAI, OpenRouter, Together, Groq, etc.

## API

### `POST /research/stream`  (Server-Sent Events)

```bash
curl -N -X POST http://localhost:8000/research/stream \
  -H 'Content-Type: application/json' \
  -d '{
        "topic": "GraphRAG explained",
        "depth": "brief",
        "use_opus_planner": true,
        "engine": "langgraph",
        "enable_critic": true
      }'
```

`engine` accepts `"langgraph"` (default) or `"crew"`. Both produce the
same events: `start`, then a `stage` event for each finished step with that
step's data (`plan`, `question` and `research_failed` per research question,
`sources`, `routing`, `research`, `critique`, `flags`), then `complete` or
`error`, then `metrics`. The `critique` event carries the score and the
counts per verdict (`supported`, `partial`, `unsupported`, `no_citation`),
how many claims code settled without the judge, and the repair rounds. A
score of `null` with `status: "critic_failed"` means the check itself failed,
which is not the same as a low score. Set `enable_critic: false` to skip the
check and the repair. `app/events.py` defines every event.

A run that takes longer than `RUN_DEADLINE_S` (default 300) ends with an
`error` event.

### `POST /research/`  (synchronous)

Returns the final `ResearchReport` (topic, summary, key_findings,
full_report, sources with the evidence text each claim was checked against,
word_count, critique, flags, failed_questions) once the pipeline
completes. Honors the same `engine` and `enable_critic` fields. The
`critique` field is `null` when `enable_critic=false`.

## Eval

Two scripts, both run against real search and a real model.

```bash
# The search step alone: planner, router and search on 8 held-out topics,
# every result rated by a blind judge. Writes to measurements/.
python -m eval.search_eval

# The whole pipeline on 10 topics, scored per report. Writes to eval_output/.
python -m eval.run --limit 3
python -m eval.run --engine crew
```

### Search step, measured

One run on 2026-12-05 on commit `cb6b7eb`, planner and judge on Claude Sonnet
through the isolated CLI. 8 topics that were not used while designing the
planner and router, 5 questions each. The judge sees title and snippet of each
result, shuffled, without source names, and rates it 2 (useful evidence), 1
(on topic) or 0. Raw data: [`measurements/search-eval-20261205T220656Z.md`](measurements/search-eval-20261205T220656Z.md).

| Topics | Questions | Coverage | Useful results per question | Relevance | Searches per question |
|---|---|---|---|---|---|
| 4 easy | 20 | 90% | 3.1 | 0.61 | 1.85 |
| 4 hard | 20 | 80% | 2.55 | 0.53 | 2.0 |
| all 8 | 40 | 85% | 2.83 | 0.57 | 1.93 |

Coverage is the share of questions with at least one result rated 2. All 8
plans parsed as JSON on the first attempt. 9% of the source searches came back
empty. Web search supplied 99 of the 113 useful results and arXiv 11, so the
other sources add little on these topics. This is one run per topic with a
judge from the same model family as the planner, so read a difference of a few
points as noise. The test covers search results only, not page reading or the
written report.

`eval.run` scores each report on `citation_validity`, `citation_grounding`
(the critic's score), `source_diversity`, `routing_precision`, `word_count`
and `elapsed_seconds`. See `eval/README.md`. Its `routing_precision` still
routes the topic, not the planned questions, so treat it as a check of the
keyword fallback only.

## Planned: Cloud Run deployment (written, not applied)

The repo contains Terraform, a CI workflow and a guard layer for running this as
a public demo on Google Cloud Run. **None of it has been applied or run in the
cloud.** There is no public URL, no cloud measurement, and the dashboard and
alerts below do not exist. This section describes the design, not a running
service.

```
 visitor ──HTTPS──▶ Cloud Run: FastAPI container, scales 0..1, 600 s timeout
                     │ 1. guards (app/guards.py): per-IP rate limit, daily run cap,
                     │    daily spend cap (persisted in GCS), max 2 concurrent runs,
                     │    max tokens per call and per request, brief depth only
                     │ 2. Planner → Router → Researcher → Writer → Critic (→ repair)
                     │ 3. one record per run (app/monitoring.py):
                     │      stdout JSON line ─▶ Cloud Logging ─▶ 6 log-based metrics
                     │      /metrics + /monitor (recent window, this instance)
                     │      Langfuse trace + citation_grounding score
                     ▼
        Secret Manager (LLM key)      Cloud Monitoring: dashboard, alert policies
                                        • error rate > 20% over 1 h
                                        • median critic score < 0.5 over 1 h
                                      Billing budget: email at 50/90/100%

 push to main ─▶ GitHub Actions: pytest · terraform validate · docker build
               ─▶ OIDC (Workload Identity Federation, no stored key)
               ─▶ Artifact Registry ─▶ gcloud run deploy ─▶ smoke test /health
```

### What the design would monitor

| Signal | Where it comes from | Where you see it | Alert |
|---|---|---|---|
| Latency p50/p95 | wall time of each run | `/monitor`, dashboard | |
| Tokens and cost per run | LangChain callback on every LLM call (`app/usage.py`), priced per 1M tokens | `/monitor`, dashboard, end of each demo run | daily spend cap stops new runs |
| Error rate | runs ending in `error` / all runs | `/monitor`, dashboard | above 20% over an hour |
| Quality | the Critic's citation-grounding score (share of the report's claims that the cited source text supports) | `/monitor`, dashboard, Langfuse score | median below 0.5 over an hour |
| Abuse | runs rejected by the guards (HTTP 429) | `/monitor`, dashboard | |

Each run writes one JSON line such as
`{"event": "research_run", "status": "ok", "latency_s": <float>, "total_tokens": <int>, "cost_usd": <float>, "critic_score": <0..1>, ...}`.
Cloud Run sends stdout to Cloud Logging, and the log-based metrics in
`infra/terraform/monitoring.tf` turn those fields into time series. The app
needs no monitoring SDK.

### Abuse and cost guards (designed for a public demo)

All on only when `DEMO_MODE=true` (set by Terraform). Defaults, all
configurable in `infra/terraform/variables.tf`:

- 5 runs per client IP per hour (rightmost `X-Forwarded-For` hop, so a forged header doesn't help)
- 100 runs per UTC day in total, and no new runs after $1 of LLM spend that day
- the daily counters live in a GCS object, so scale-to-zero restarts don't reset them
- at most 2 runs at once, 1 Cloud Run instance
- 1,200 output tokens per LLM call (2,500 for the writer and the repair call), 60,000 tokens per request
- brief depth and critic forced on, either engine, topics up to 200 characters
- a cheap default model (Gemini Flash-Lite through its OpenAI-compatible API)

### Measured numbers

Taken from real runs with `scripts/measure.py`, which sends requests through
`/research/stream` and reads each run's final `metrics` event. Raw data and
per-run rows are in [`measurements/`](measurements/).

| Setup | Runs | Latency p50 / p95 | Tokens per run | Cost per run (API-equivalent) | Critic score (mean) |
|---|---|---|---|---|---|
| **Cloud Run demo** (Gemini Flash-Lite) | _pending first deploy_ | | | | |
| Local, isolated Claude CLI (Sonnet), LangGraph, 2026-12-05 | 5 of 5 ok | 44 s / 67 s | 33k | $0.17 API-equivalent | 0.84 (range 0.75 to 0.97) |
| Local, isolated Claude CLI (Sonnet), CrewAI, 2026-12-05 | 2 of 2 ok | 45 s / 63 s | 33k | $0.17 API-equivalent | 0.84 (0.82 and 0.86) |
| Before the redesign: local Claude CLI (Sonnet), 2026-12-01 | 5 of 5 ok | 240 s / 269 s | 259k (97% input) | $0.63 API-equivalent | 0.59 (range 0.55 to 0.63) |

How to read these rows. They are local baselines on one machine. The cost
column is an estimate priced per 1M tokens, not money spent: these runs went
through a Claude subscription. Brief depth, the first topics of `eval/topics.yaml`, sequential.

The drop from 240 s to 44 s and from 259k to 33k tokens has two causes that
this table cannot separate: the CLI no longer loads the local user's own
setup into every call (see `measurements/cli-isolation-20261205.md`), and
brief depth now plans 3 questions instead of up to 5. A LangGraph run made 6
to 8 LLM calls: 1 planner, 3 researcher, 1 writer, 1 judge, and 2 more when a
repair ran (1 of the 5 runs). Reports were 416 to 543 words against a target
of about 450.

The two critic scores are not the same measurement. The old critic checked
only cited sentences against short search snippets. The new one counts
every sentence in the findings and the analysis and checks it against page
passages. So 0.84 against 0.59 says the new reports pass the new check more
often than the old reports passed the old one. It does not say reports are
that much more accurate. No hand-labelled claim set exists yet to settle that.

On the CLI backend the researcher still runs its questions one at a time,
because two CLI processes cannot start at once. An HTTP backend runs them in
parallel. The cloud row gets filled by running
`python scripts/measure.py --base-url <service URL> --runs 5 --label cloud`
after the first deploy. The quality alert threshold (0.5) was set against the
old critic's 0.55 to 0.63 range and should be revisited once cloud runs exist.

### Deploy (not done yet)

The one-time setup (project, billing, API key, `terraform apply`, four GitHub
variables) is written up in **[docs/DEPLOY.md](docs/DEPLOY.md)**. It has not
been carried out. The monthly cost in that file is an estimate, not observed.
CI would deploy on every push to `main` only after that setup exists.

How each piece works, with interview questions: [docs/LEARNING.md](docs/LEARNING.md).
Hands-on tasks: [docs/EXERCISES.md](docs/EXERCISES.md).

> **Note:** `LLM_BACKEND=claude` only works locally, because the Claude CLI
> isn't logged in on a remote host. In the cloud every step, the planner
> included, runs on the one OpenAI-compatible model that is configured. Both
> engines use it. The CrewAI engine has not been run on Cloud Run yet, so its
> memory use there is unmeasured. `fly.toml` is kept as an alternative host
> but is not maintained alongside the Cloud Run setup.

## Known limits

- **No authentication.** Every endpoint is open. The only protection is the
  rate limit and caps in `app/guards.py`, and those switch on only with
  `DEMO_MODE=true`. Do not expose a local run to the internet.
- Not deployed, so no cloud numbers, no load testing, and the monitoring and
  alerts are untested against real traffic.
- The per-IP limiter is in memory and assumes one instance.
- The critic checks that wording and numbers appear in the cited text. It does
  not check that the source is correct. It compares words, not word order, so
  "Berlin beat Hamburg" passes against "Hamburg beat Berlin".
- The cost figures are API-equivalent estimates from subscription runs.
- Repair is capped at 2 rounds (`MAX_REPAIR_ITERATIONS` in
  `app/agents/critic.py`), so a report can still end under the 0.75 score.

## Tech

Python 3.11 · FastAPI · LangGraph (`Send` fan-out, conditional edges, typed
state) · CrewAI · LangChain · langchain-claude-code · ChatOpenAI (any
OpenAI-compatible provider) · Pydantic v2 · Langfuse · httpx · ddgs ·
trafilatura · readability-lxml · PyMuPDF · arXiv API · Wikipedia API ·
GitHub Search API · HN/Algolia API.

## Files worth reading

- `app/agents/planner.py`: the JSON plan, drift repair, retry, fallback
- `app/tools/router.py`: intent table plus keyword score, per-source queries
- `app/tools/sources.py`: the four API clients, with a retry on a shorter query
- `app/agents/researcher.py`: one question from routing to a cited answer
- `app/evidence/`: fetch, extract, chunk, rank
- `app/agents/writer.py`: structured reply, word targets, truncation flag
- `app/agents/verify.py`: the checks that need no LLM
- `app/agents/critic.py`: claim extraction, the judge, sentence repair, the loop
- `app/graph/pipeline.py`: the LangGraph engine (`Send` per question, critic loop)
- `app/crew/pipeline.py`, `app/crew/llm.py`: the CrewAI engine and its model bridge
- `app/events.py`: the one event stream both engines feed
- `app/routes/research.py`: sync and SSE endpoints, guards, deadline, run record
- `app/config.py`: backends, the isolated Claude CLI, timeouts
- `app/usage.py`: token and cost accounting per request, token budget
- `app/guards.py`: rate limit, daily caps, concurrency, request clamping
- `app/monitoring.py`: run records, structured log line, `/metrics` window
- `app/static/index.html`, `app/static/monitor.html`: demo UI and monitoring page
- `eval/search_eval.py`: held-out test of the search step with a blind judge
- `eval/run.py`, `eval/metrics.py`, `eval/topics.yaml`: end-to-end eval on 10 topics
- `infra/terraform/`: Cloud Run, secrets, keyless CI auth, metrics, dashboard, alerts
- `.github/workflows/ci.yml`: lint, test, validate, build, deploy
- `scripts/measure.py`: end-to-end latency, cost and quality measurement
