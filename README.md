# Multi-Agent Research & Report Pipeline

> **Stack:** LangGraph · CrewAI · FastAPI · Pydantic · Langfuse · Docker · GitHub Actions · Google Cloud Run · Terraform · Cloud Monitoring
> **Live demo:** _not deployed yet. One-time setup in [docs/DEPLOY.md](docs/DEPLOY.md); the URL goes here after it._
> **Monitoring:** `/monitor` on the live service, plus a Cloud Monitoring dashboard and two alert policies ([how it works](#running-it-as-a-monitored-public-service))

4-agent orchestration pipeline (**Planner → Researcher → Writer →
Critic**) wired across **two interchangeable engines** — a LangGraph
typed-state machine with a conditional repair edge and a CrewAI
sequential crew — selectable per request. Strict role boundaries are
enforced via Pydantic structured outputs. The Critic audits every
citation against its source snippet and triggers a one-shot Writer
repair pass when grounding is too low, making the pipeline
**self-correcting**. Produces **2,000+ word research reports with
verifiable source citations** drawn from arXiv, Wikipedia, GitHub,
Hacker News, and DuckDuckGo via a per-question router. Deployed as an
async FastAPI service with Docker containerization, GitHub Actions
CI/CD, and Langfuse observability on every agent and LLM call. Ships
with a YAML-driven eval harness that scores runs on citation validity,
grounding, source diversity, and routing precision.

![demo](docs/demo.gif)
*(Drop a 30-second screen recording at `docs/demo.gif` after first deploy.)*

---

## Why this is interesting

- **Self-correcting via the Critic agent.** After the Writer, a fourth
  `critic` node extracts every `[N]`-cited sentence, looks up the cited
  snippets in `sources`, and asks the worker LLM for a per-claim verdict
  (`supported / partial / unsupported / no_citation`). The aggregate
  grounding score is exposed on `ResearchReport.critique`. If the score
  drops below `REPAIR_THRESHOLD` (0.75) **and** there is at least one
  `unsupported` claim, a conditional LangGraph edge routes to a
  `writer_repair` node that rewrites only the flagged claims — capped
  at one repair pass so cost is bounded. Disable via `enable_critic:
  false` in the request body. See `app/agents/critic.py`.
- **Two engines, one SSE contract.** Send `"engine": "langgraph"` (default)
  or `"engine": "crew"` and get identical `start / stage / plan / routing
  / sources / research / critique / complete` event shapes back.
  LangGraph runs a typed `PipelineState` through a compiled graph with
  the conditional critic→repair edge; CrewAI runs sequential
  `Crew.kickoff` calls wrapped in manual phase orchestration so the SSE
  stream still emits per-stage deltas. The Researcher and Critic are
  shared between both engines — the divergence is only in planning and
  writing.
- **Eval harness built on the same Critic.** `python -m eval.run` pushes
  a curated 10-topic set (in `eval/topics.yaml`, spanning the five
  routing categories) through the pipeline and scores each run on six
  metrics — `citation_validity`, `citation_grounding` (reuses the
  Critic), `source_diversity`, `routing_precision`, `word_count`,
  `elapsed_seconds`. Outputs a per-topic JSON dump and an aggregate
  markdown table. See `eval/README.md`.
- **Strict role boundaries.** Each agent's output is parsed into a Pydantic
  schema (`PipelineState`, `ResearchReport`, `Source`) before the next
  agent runs. The Researcher cannot fabricate sources because the schema
  enforces a structured `list[Source]` with `title` / `url` / `snippet`
  fields; the Writer cannot leak between citations because the report is
  validated as `ResearchReport` with `key_findings`, `summary`,
  `full_report`, `word_count`, and a `sources` list.
- **Per-question source routing.** A rule-based router inspects each
  planner-generated sub-question (alongside the original topic) and picks
  2–4 sources from arXiv / Wikipedia / GitHub / HN / DDG. "Best vector DB
  libraries" hits GitHub; "what is GraphRAG" hits Wikipedia; "latest agent
  frameworks 2026" hits Hacker News. The routing decision for each
  sub-question is streamed back to the UI so you can see *why* a source
  was chosen.
- **Verifiable citations.** Every claim in the final report carries `[1]
  [2] [3]` markers that map to the `sources` array — citations are not
  free-text, they are array indices into a structured-output Pydantic
  list, which makes them tamper-evident.
- **Hybrid LLM stack with cost control.** Planner runs on Claude (Sonnet
  default, togglable to **Opus** via the `use_opus_planner` UI flag);
  Researcher and Writer run on a cheaper OpenAI-compatible model
  (GLM-5-turbo by default via Z.ai). Set `LLM_BACKEND=claude` to route
  the whole pipeline through the Claude CLI subscription for local
  testing without API spend; the CrewAI engine bridges Claude CLI into
  CrewAI agents via `app/crew/llm.py`.
- **Async fan-out, throttled by backend.** The Researcher dispatches all
  N sub-questions in parallel via `asyncio.gather` against rate-friendly
  HTTP-API LLMs; an `asyncio.Semaphore(1)` serializes calls automatically
  when the backend is the Claude CLI (which can't be spawned
  concurrently on Windows event loops). Each CLI call is pushed to
  `asyncio.to_thread` so uvicorn's loop isn't blocked.
- **Live SSE pipeline view.** Stage transitions, the per-question routing
  panel, and previewed source URLs all stream to the browser via
  Server-Sent Events before the Writer composes the final report.
- **Langfuse observability.** Every agent and LLM call is wrapped in
  `@observe` / `trace_llm` spans capturing input, output, model, latency,
  routing decisions, and source counts. The instrumentation degrades to
  a no-op when `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` aren't set,
  so the pipeline runs unchanged without an account. Module:
  `app/observability.py`.

## Architecture

```
                 ┌──────────────────┐
   POST /research│   Planner        │  Claude Sonnet/Opus  (or GLM in cloud mode)
   /stream  ───▶ │  (3-5 questions) │  engine ∈ {langgraph, crew}
                 └────────┬─────────┘
                          ▼
                 ┌──────────────────┐
                 │   Router         │  rule-based; topic + question
                 │  per question    │
                 └────────┬─────────┘
                          ▼
        ┌─────────┬─────────┬─────────┬──────────┬─────────┐
        │  arXiv  │   Wiki  │ GitHub  │   HN     │   DDG   │   parallel,
        │  (paper)│ (concept)│ (code) │ (trend)  │(fallback)│   per question
        └────┬────┴────┬────┴────┬────┴────┬─────┴────┬────┘
             └─────────┴─────────┴─────────┴──────────┘
                                ▼
                 ┌──────────────────┐
                 │   Researcher     │  GLM-5-turbo (or Claude in local mode)
                 │ cite-and-synthe- │  asyncio.gather across questions
                 │ size per question│  (shared across both engines)
                 └────────┬─────────┘
                          ▼
                 ┌──────────────────┐
                 │     Writer       │  GLM-5-turbo (or Claude in local mode)
                 │ assemble report  │
                 └────────┬─────────┘
                          ▼
                 ┌──────────────────┐
                 │     Critic       │  audit each [N] claim against
                 │ verdict per claim│  its source snippet → score
                 └────────┬─────────┘
                          ▼
                 ┌── score<0.75 ──┐
                 │                │
                 ▼                ▼
       ┌────────────────┐    Markdown + sources +
       │ Writer repair  │    critique streamed via SSE
       │ (one pass max) │           │
       └────────┬───────┘           │
                ▼                   ▼
              re-critique     Langfuse traces
                                    (agents + LLM calls)
```

## Quickstart (local)

```bash
git clone https://github.com/axon011/multi-agent-pipeline
cd multi-agent-pipeline
pip install -r requirements.txt

# .env — pick ONE of the two configurations below

# (A) GLM-5-turbo via Z.ai — cheapest, requires top-up at z.ai
LLM_API_KEY=...
LLM_BASE_URL=https://api.z.ai/api/coding/paas/v4
LLM_MODEL=glm-5-turbo
LLM_BACKEND=glm                                # default

# (B) Claude via subscription (local only — needs `claude` CLI logged in)
LLM_BACKEND=claude

# Optional — Langfuse observability (no-op if unset)
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=https://cloud.langfuse.com

# run
uvicorn app.main:app --reload --port 8000
```

Open `http://localhost:8000/`.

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
same event sequence: `start`, `stage`, `plan`, `routing`, `sources`,
`research`, `critique`, `complete` (or `error`). The `critique` event
carries `{score, supported, unsupported, total_claims, repaired}`. Set
`enable_critic: false` to skip the audit + repair entirely. Each
event's payload is a JSON object — see `app/routes/research.py` for the
schema.

### `POST /research/`  (synchronous)

Returns the final `ResearchReport` (topic, summary, key_findings,
full_report, sources, word_count, critique) once the pipeline
completes. Honors the same `engine` and `enable_critic` fields. The
`critique` field is `null` when `enable_critic=false`.

## Eval

```bash
# Defaults: langgraph engine, brief depth, critic on
python -m eval.run

# Smoke run
python -m eval.run --limit 3

# CrewAI engine
python -m eval.run --engine crew
```

Outputs land in `eval_output/<timestamp>/`:

- `summary.md` — markdown table + aggregate metrics
- `summary.json` — machine-readable metrics
- `<topic-slug>.json` — full report + per-topic metrics

Six metrics per topic: `citation_validity` (free), `citation_grounding`
(reuses the Critic), `source_diversity`, `routing_precision`,
`word_count`, `elapsed_seconds`. See `eval/README.md` for details and
cost notes.

## Running it as a monitored public service

The same pipeline runs as a public demo on Google Cloud Run. Visitors submit a
topic, watch the agents' steps stream in, and get the report with its run
metrics. Everything around it is code in this repo.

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

### What is monitored, and how

| Signal | Where it comes from | Where you see it | Alert |
|---|---|---|---|
| Latency p50/p95 | wall time of each run | `/monitor`, dashboard | |
| Tokens and cost per run | LangChain callback on every LLM call (`app/usage.py`), priced per 1M tokens | `/monitor`, dashboard, end of each demo run | daily spend cap stops new runs |
| Error rate | runs ending in `error` / all runs | `/monitor`, dashboard | above 20% over an hour |
| Quality | the Critic's citation-grounding score (share of cited claims their source snippet supports) | `/monitor`, dashboard, Langfuse score | median below 0.5 over an hour |
| Abuse | runs rejected by the guards (HTTP 429) | `/monitor`, dashboard | |

Each run writes one JSON line such as
`{"event": "research_run", "status": "ok", "latency_s": <float>, "total_tokens": <int>, "cost_usd": <float>, "critic_score": <0..1>, ...}`.
Cloud Run sends stdout to Cloud Logging, and the log-based metrics in
`infra/terraform/monitoring.tf` turn those fields into time series. The app
needs no monitoring SDK.

### Abuse and cost guards (public demo)

All on only when `DEMO_MODE=true` (set by Terraform). Defaults, all
configurable in `infra/terraform/variables.tf`:

- 5 runs per client IP per hour (rightmost `X-Forwarded-For` hop, so a forged header doesn't help)
- 100 runs per UTC day in total, and no new runs after $1 of LLM spend that day
- the daily counters live in a GCS object, so scale-to-zero restarts don't reset them
- at most 2 runs at once, 1 Cloud Run instance
- 1,200 output tokens per LLM call, 60,000 tokens per request
- brief depth, LangGraph engine and critic forced on; topics up to 200 characters
- a cheap default model (Gemini Flash-Lite through its OpenAI-compatible API)

### Measured numbers

Taken from real runs with `scripts/measure.py`, which sends requests through
`/research/stream` and reads each run's final `metrics` event. Raw data and
per-run rows are in [`measurements/`](measurements/).

| Setup | Runs | Latency p50 / p95 | Tokens per run | Cost per run | Critic score (mean) |
|---|---|---|---|---|---|
| **Cloud Run demo** (Gemini Flash-Lite) | _pending first deploy_ | | | | |
| Local, Claude CLI backend (Sonnet), 2026-12-01 | 5 of 5 ok | 240 s / 269 s | 259k (97% input) | $0.63 API-equivalent | 0.59 (range 0.55 to 0.63) |

How to read the local row: it is a baseline, not the demo. Every Claude CLI
call carries the CLI's own large system prompt, which is why 97% of the tokens
are input. On this backend the Researcher also runs its questions one at a
time, so latency is far above what the parallel cloud setup should show.
Output was 4.8k to 9.7k tokens per run over 8 to 10 LLM calls, and 3 of the 5
reports went through the repair pass. The cloud row gets filled by running
`python scripts/measure.py --base-url <service URL> --runs 5 --label cloud`
after the first deploy. The quality alert threshold (0.5) sits below the
measured 0.55 to 0.63 range on purpose, so it flags a real drop instead of
firing on normal runs.

### Deploy

One-time setup (project, billing, API key, `terraform apply`, four GitHub
variables) is in **[docs/DEPLOY.md](docs/DEPLOY.md)**, each command explained,
with the expected monthly cost (€0 to €2 for a portfolio demo). After that,
every push to `main` deploys.

How each piece works, with interview questions: [docs/LEARNING.md](docs/LEARNING.md).
Hands-on tasks: [docs/EXERCISES.md](docs/EXERCISES.md).

> **Note:** `LLM_BACKEND=claude` only works locally, because the Claude CLI
> isn't logged in on a remote host. The CrewAI engine always uses the Claude
> CLI bridge (`app/crew/llm.py`), so it is local-only too; the cloud demo runs
> the LangGraph engine. `fly.toml` is kept as an alternative host but is not
> maintained alongside the Cloud Run setup.

## Tech

Python 3.11 · FastAPI · LangGraph (conditional edges + typed state) ·
CrewAI · LangChain · langchain-claude-code · ChatOpenAI (any
OpenAI-compatible provider) · Pydantic v2 · Langfuse · httpx · ddgs ·
PyYAML · arXiv API · Wikipedia API · GitHub Search API · HN/Algolia
API.

## Files worth reading

- `app/graph/pipeline.py` — LangGraph wiring with conditional critic→repair edge
- `app/crew/pipeline.py` — CrewAI sequential crews + appended critic phase
- `app/crew/llm.py` — Claude CLI bridge into CrewAI
- `app/agents/{planner,researcher,writer,critic}.py` — the four nodes
- `app/agents/critic.py` — claim extraction, verdict parsing, repair loop
- `app/tools/router.py` — keyword-based source selection
- `app/tools/sources.py` — five free-API clients
- `app/observability.py` — Langfuse spans (no-op fallback)
- `app/routes/research.py` — sync + SSE endpoints (both engines)
- `app/static/index.html` — the live demo UI
- `eval/run.py` — eval harness CLI
- `eval/metrics.py` — six per-topic metrics (free + LLM-judge via Critic)
- `eval/topics.yaml` — curated 10-topic set across routing categories
- `app/usage.py` — per-request token and cost accounting, token budget
- `app/guards.py` — rate limit, daily caps, concurrency, request clamping
- `app/monitoring.py` — run records, structured log line, `/metrics` window
- `app/static/monitor.html` — the live monitoring page
- `infra/terraform/` — Cloud Run, secrets, keyless CI auth, metrics, dashboard, alerts
- `.github/workflows/ci.yml` — test, validate, build, deploy
- `scripts/measure.py` — end-to-end latency/cost/quality measurement
