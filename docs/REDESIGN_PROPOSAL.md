# Redesign proposal: faster, cheaper, better grounded

Status: proposal only, no code changes. Written 2026-12-01 against branch
`axon011/deploy-monitored-cloud-demo` (PR #1, commit `4033a2c`).

How to read the numbers. Every number has a source in brackets:

- **[baseline]** is `measurements/local-claude-cli-20261201T144128Z.md`, five sequential runs through `/research/stream` on the Claude CLI backend.
- **[profile]** is one extra instrumented run I did for this proposal (topic "What is GraphRAG?", same backend, same code). The method and script are in the appendix.
- **[code]** means I read it in the source. The file is named.
- **[price]** is list prices: Anthropic prices from the Anthropic model table (cached 2026-11-03), Gemini prices from the values this repo already assumes in `infra/terraform/variables.tf`, which the repo itself says to confirm before use.
- **Estimate** means I have not measured it. Treat it as a guess with stated assumptions, not a result.

One run is one data point. The profile agrees with the baseline on totals (230 s vs 240 s p50, $0.67 vs $0.63), so I use it for the per-stage split, not as a new baseline.

---

## 1. Current architecture

```mermaid
flowchart TD
    A["POST /research/stream"] --> P["Planner<br/>1 LLM call"]
    P --> Q{"3-5 questions<br/>(5 in the profile)"}
    Q --> R1
    subgraph R1["Researcher, once per question<br/>(one at a time on the CLI backend)"]
        direction LR
        RT["route_sources<br/>regex rules, no LLM"] --> S["search_many<br/>arXiv, Wikipedia, GitHub,<br/>HN, DuckDuckGo in parallel"]
        S --> L["LLM synthesis<br/>1 call, sees up to 8 snippets"]
    end
    R1 --> M["merge + dedupe sources,<br/>renumber [N] citations"]
    M --> W["Writer<br/>1 LLM call"]
    W --> C["Critic<br/>1 LLM call, judges each cited<br/>sentence against its snippets"]
    C -->|"score < 0.75 and at least<br/>one unsupported claim"| RP["Repair<br/>1 LLM call, rewrites the whole report"]
    RP --> C2["Re-critique<br/>1 LLM call"]
    C -->|otherwise| E["complete + metrics SSE events"]
    C2 --> E
```

So a run makes 8 LLM calls without repair and 10 with it. That matches the baseline, where every run made 8 or 10 calls [baseline]. Search uses only free APIs with no keys [code: `app/tools/sources.py`].

### Where the time and tokens go

Per stage, from the profiled run [profile]. "CLI overhead" is wall time of the call minus the `duration_api_ms` the CLI itself reports. That time goes to starting the CLI subprocess, not to the model.

| Stage | LLM calls | Wall time | of which model API | of which CLI overhead | Input tokens | of which the stage's own prompt (estimate) | Output tokens | API-equivalent cost |
|---|---|---|---|---|---|---|---|---|
| Planner | 1 | 14.7 s | 4.5 s | 8.7 s | 23,860 | ~50 | 168 | $0.092 |
| Researcher (5 questions) | 5 | 117.9 s | 74.7 s | 36.4 s | 121,603 | ~2,200 | 2,966 | $0.294 |
| ...web search inside it | 0 | 6.9 s | | | | | | free |
| Writer | 1 | 33.5 s | 22.4 s | 11.1 s | 26,097 | ~2,500 | 1,154 | $0.074 |
| Critic | 1 | 21.3 s | 13.1 s | 8.2 s | 25,778 | ~2,100 | 901 | $0.069 |
| Repair | 1 | 26.2 s | 18.6 s | 7.6 s | 25,697 | ~2,200 | 1,761 | $0.082 |
| Re-critique | 1 | 15.7 s | 8.6 s | 7.1 s | 25,359 | ~1,700 | 563 | $0.062 |
| **Total** | **10** | **229.9 s** | **141.9 s** | **79.1 s** | **248,394** | **~10,800** | **7,513** | **$0.673** |

The own-prompt column is an estimate: I counted the characters the pipeline sends (43,129 in total) and divided by 4. Everything else in the table comes from the CLI's usage report.

What the table says:

1. **About 96% of input tokens are the CLI's own context, not the pipeline's prompts.** Each call carries about 24k tokens. The pipeline's prompts add only 50 to 2,500 tokens per call. The README's 97% figure [baseline] agrees.
2. **Cache writes are 78% of the cost.** Each call reads about 12k tokens from cache but writes another 12k to 14k fresh (140,723 cache-write tokens in total). At the Sonnet rates the CLI bills by, cache writes cost $0.53, cache reads $0.03, and output $0.11 [profile]. The pipeline pays to cache context it never reuses.
3. **A third of the wall time is subprocess start-up.** The CLI adds 7 to 11 s per call, 79 s per run [profile].
4. **The Researcher runs its 5 questions one after another.** On the CLI backend `concurrency = 1` [code: `app/agents/researcher.py`], so 5 calls take 118 s. On the HTTP backends the code already runs them in parallel.
5. **Web search is cheap.** 0.85 to 1.78 s per question, 6.9 s in total [profile]. It is not worth optimising.
6. **The repair pass rewrites the whole report.** It produced 1,761 output tokens, the most of any call, to change a handful of sentences [profile].

Caveat: this API-equivalent cost is what the CLI reports. On a Claude subscription the marginal cost per call is zero. The cloud demo uses Gemini Flash-Lite and has not been measured yet; the README row says "pending first deploy" [code: `README.md`].

### Why grounding is 0.59

From the profiled run and the code:

- **The evidence is search snippets, and they are short.** Mean snippet length was 147 to 239 characters per question [profile]. Hacker News snippets are just "N points · M comments", and GitHub snippets are repository descriptions [code: `app/tools/sources.py`]. Few factual claims can be proven from that.
- **So the Researcher and Writer fill gaps from the model's own knowledge and attach the nearest citation.** In the profiled run the critic marked 7 of 8 claims "partial" and 1 "unsupported", with reasons like "neither snippet explicitly mentions..." [profile]. The claims were plausible. The cited snippets just did not contain them.
- **Repair does not fix it.** It can only reword or delete claims against the same thin snippets, and it ignores "partial" claims. In the baseline, the three repaired runs ended at 0.55, 0.62 and 0.58, no higher than the two unrepaired runs at 0.62 and 0.58 [baseline]. The profiled run scored 0.44 after repair [profile].
- **Two routed sources often return nothing.** In the profile, GitHub returned 0 results for both of its queries and Wikipedia returned 0 for two of its three. DuckDuckGo carried every question [profile].
- **Small bugs push the score down** [code]:
  - `critic.py` cuts snippets to 300 characters, but the Researcher saw up to 500, so the critic can miss the very text a claim came from.
  - In LangGraph, the re-critique after repair runs on the repair LLM at temperature 0.4 instead of the critic's 0.1 (`run_writer_repair` passes its own `llm`).
  - When the critic's JSON fails to parse, every claim defaults to "partial", which scores 0.5.
  - When search returns nothing, the Researcher still asks the LLM to answer `(no search results found)`, which produces notes with no evidence behind them.

---

## 2. Efficiency options

Effort scale: S is under half a day, M is half a day to a day, L is one to three days. Latency and cost effects are relative to the profiled run unless stated.

| # | Option | Latency effect | Cost effect | Quality effect | Effort | Risk |
|---|---|---|---|---|---|---|
| E1 | **Replace the CLI backend with direct API calls** (Anthropic SDK, keep the OpenAI-compatible path for Gemini) | Removes ~79 s of subprocess overhead [profile] and the 24k-token prefill on every call. Estimate: 230 s down to 90 to 110 s with no other change. | Input drops from ~248k to ~11k to 15k tokens per run (estimate, from the own-prompt column). See E3 for prices. | Neutral if the model stays the same. | M | Needs a paid key, and none is configured on this machine. Spend guards already exist [code: `app/guards.py`, `app/usage.py`]. |
| E2 | **Parallel research fan-out** | Researcher stage from 118 s to roughly its longest call. Estimate: 6 to 10 s on a direct API, since output is 400 to 900 tokens per question [profile]. | None | Neutral | S once E1 is done; the code path exists. On the CLI it needs the spawn race fixed first. | Rate limits: 429s on free tiers, and unauthenticated GitHub search allows 60 requests per hour [code comment]. |
| E3 | **Per-role model routing**: Haiku 5.5 for research and claim checks, Sonnet 5.5 for planning and writing | Small models are usually faster per token. Not measured here. | Estimate: ~$0.02 to $0.035 per run vs ~$0.07 with Sonnet 5.5 everywhere. Assumes ~14k input and ~4k output tokens per run, repair on 60% of runs (3 of 5 in [baseline]), and [price] Haiku 5.5 $0.10/$0.50 and Sonnet 5.5 $2/$10 per MTok. Gemini Flash-Lite everywhere would be ~$0.01 (estimate, at the repo's assumed $0.25/$1.50). | Risk of looser paraphrase in research notes, which would lower grounding. Must be A/B tested on the eval set. | S | Quality regressions that only an eval run catches. |
| E4 | **Prompt and result caching** | Prompt caching barely helps after E1. Each role's system prompt is a few hundred tokens, below the 512 to 4,096-token minimum the API caches [price]. A search-result cache keyed on (source, query) saves the ~7 s of search per run. A report cache for repeated demo topics makes those runs instant. | Repeat demo topics cost $0 | Neutral. Cached search also makes eval runs repeatable, which the CI gate in D2 needs. | S | Stale results. Use a TTL of a day or so. |
| E5 | **Smaller context windows** | Small after E1. The pipeline's own prompts total ~10.8k tokens per run (estimate). Most of the bloat was the CLI. | Small | Cutting from 8 to 5 snippets per question would likely hurt grounding. | S | Not worth doing on its own. |
| E6 | **Early stopping** | Skip the LLM call when a question finds no sources. Cap brief depth at 3 questions: the planner produced 5 for a "brief" request [profile]. Each question removed saves one call. Skip repair when only 1 claim is unsupported, and drop that sentence in code instead. | Proportional to calls saved, ~10% to 20% (estimate) | Positive: removes notes with no evidence. Fewer questions may make reports shorter. | S | The report shrinks when sources are thin. That is the honest outcome. |
| E7 | **Stream partial results** | Total time unchanged. Time to the first report text: today the Writer starts at 133 s [profile], and the UI shows nothing before 230 s. With E1 and E2, writer tokens could appear at around 15 to 20 s (estimate). | None | Neutral. Show "draft" until the critic finishes, then "verified". That makes the critic visible to the user. | M: LangGraph `astream` with `stream_mode="messages"` plus UI work | The repair step can change text the user has already read. Mark repaired sentences instead of silently swapping them. |
| E8 | **Sentence-level repair** (my addition) | Repair today writes 1,761 tokens in 26 s [profile]. Patching only the flagged sentences would be ~200 to 400 tokens, about 5 s (estimate). Re-critique then checks only the changed sentences. | Cuts the repair-path cost by ~70% (estimate) | Positive. It can also handle "partial" claims, which full rewrites ignore. | M | Patching sentences by position needs stable sentence IDs. |
| E9 | **Structured outputs for planner and critic** (my addition) | Slightly fewer output tokens | Small | Positive. Removes the parse-failure path that silently scores everything 0.5, and the regex parsing of the plan. | S | Needs a provider that supports JSON schema output. Anthropic and Gemini both do. |
| E10 | **Batch API for eval runs** (my addition) | Eval runs are not latency-sensitive | 50% off eval runs on Anthropic [price] | Neutral | S | Results arrive within hours, not seconds. Not suitable for the CI gate. |

Recommended set: E1, E2, E3, E6 and E8 do most of the work. E7 matters for the demo. E4 is a small add that also helps the CI gate.

Projected latency after E1, E2, E3, E6 and E8 (estimate, assuming 50 to 80 output tokens per second; I did not measure this):

| Stage | Estimate |
|---|---|
| Planner, ~200 output tokens | 3 to 4 s |
| Search (measured 0.9 to 1.8 s per question [profile]) | ~2 s, parallel |
| Research synthesis, parallel, ~400 output tokens each | 6 to 10 s |
| Writer, ~1,200 output tokens | 15 to 24 s |
| Critic, ~600 output tokens with short verdicts | 8 to 12 s |
| Sentence repair plus re-check, when triggered | +10 to 15 s |
| **Total** | **~35 to 50 s without repair, ~50 to 65 s with it** |

So p50 under 60 s looks reachable if repair runs on half the runs or fewer. Bundle B should get there by making the first draft better grounded.

---

## 3. Quality options (target: citation grounding of 0.8 or more)

| # | Option | Expected effect | Effort | Risk |
|---|---|---|---|---|
| Q0 | **Free fixes**: match the critic's snippet length to what the Researcher saw, re-critique at the critic temperature, make parse failures retry once instead of scoring 0.5, and skip synthesis when a question has no sources | Small but certain. These remove measurement errors more than they improve the reports. | S | None |
| Q1 | **Fetch real evidence.** Fetch the top pages per question (httpx plus a readability extractor such as trafilatura, 3 s timeout, in parallel), split them into ~500-character passages, and keep the top 5 to 8 by BM25 against the question. Researcher and critic then see passages instead of 150 to 240-character snippets. | The largest single lever, because the root cause is missing evidence (section 1). Estimate: 0.59 to around 0.75 on its own. Unverified. | M to L | +2 to 4 s per run (estimate). Paywalled and JS-only pages will fail, so fall back to the snippet. Respect robots.txt. Input tokens grow by ~1k per question. |
| Q2 | **Claim-level verification with quotes.** Split the report into atomic claims. For each claim, retrieve the best passage from its cited source, then ask the model for a verdict plus the exact supporting quote. Code checks that the quote really appears in the passage. A missing quote means "unsupported", whatever the model says. | Makes the critic harder to fool and gives the UI something to show (D1). Gives grounding a hard definition. | M | Stricter checking may lower the score at first. That is fine, because the number becomes more honest. |
| Q3 | **Source reranking and source quality scores.** Score each source on type (paper, official docs and Wikipedia above SEO blogs), on passage relevance (BM25, or a small cross-encoder later), and on whether it contains claim text at all. Hacker News "points · comments" snippets become pointers, not evidence. | Fewer weak citations. Estimate +0.03 to 0.05 on top of Q1. Unverified. | S to M | Domain lists need upkeep. Keep them small and in one file. |
| Q4 | **Better repair loop.** For each failed claim: re-search with a query built from the claim, then rewrite the claim to match the found quote, or delete it. Handle "partial" as well as "unsupported". Re-check only the changed sentences. Allow at most 2 rounds under the existing token budget. | Turns repair from a no-op (section 1) into a real fix | M | Longer runs when it fires. Bound it by tokens, not just rounds. |
| Q5 | **Cite-then-write.** The Researcher returns structured claims, each with a source index and a quote. The Writer may only combine and phrase those claims. | Stops the model's own knowledge leaking into the report, which was the failure in the profiled run | M | Prose gets stiffer. The Writer prompt needs tuning against the eval. |
| Q6 | **Check the checker.** Hand-label 50 claims from eval runs as supported or not, and measure how often the critic agrees. | Without this, "0.8 grounding" is the system grading itself, and an interviewer will ask who grades the grader. | S: half a day of labelling | None. Worth doing before claiming any grounding number. |

Recommended order: Q0, then Q1 with Q3, then Q2 with Q4, with Q6 in parallel. Q5 is the next step if the score stalls below 0.8.

---

## 4. What would make it distinctive

Many portfolios have a planner, researcher and writer graph. To stand out, the project needs to be useful to a client, measurable, and easy to demo in two minutes. These are my four picks:

**D1. Bring your own sources, with an evidence view.**
*Pitch: "Point it at your PDFs or docs site, and every sentence in the report links to the exact passage it came from, with a pass or fail verdict."*
Upload PDFs or give a sitemap URL. Parse with pypdf, keep crawling to one domain with a page cap, and index into SQLite FTS5 (BM25, no new infrastructure). Add a `local` source to the router. In the UI, hovering a sentence shows its passage and verdict, and sentences the critic removed appear struck through. This fits forward deployed roles best: it is the "deploy on the client's own knowledge" story, and it reuses Q1 and Q2. Effort L (2 to 3 days). Risk: uploads on a public demo raise privacy and abuse problems. Keep uploads local-only, or make them per-session, size-capped and deleted after an hour.

**D2. An evaluation regression gate in CI.**
*Pitch: "A pull request that lowers citation grounding fails CI, like a broken unit test."*
Run the 10 topics in `eval/topics.yaml` on a cheap model with recorded search results (E4), so only the LLM varies. Compare against a baseline JSON committed on `main`, and post the table as a PR comment. Estimated cost per CI run: 10 topics × ~$0.01 to $0.035 = $0.10 to $0.35. Effort M. Risk: LLM noise makes the gate flaky. The baseline spread was 0.55 to 0.63 over 5 runs [baseline], so the tolerance must come from measured variance (about ±0.05), or each topic must run twice.

**D3. Quality and cost modes, with the trade-off published.**
*Pitch: "Fast, Balanced and Thorough modes, each with measured cost, p50 and grounding on the same 10 topics, and a chart of the trade-off."*
A mode is a named config: model per role, number of questions, whether pages are fetched, how many repair rounds. The eval harness writes the table and the chart on every release, so the README numbers never go stale. This also covers the "public leaderboard of configurations" idea without building a separate site. Effort M once A and B exist. Risk: low.

**D4. The pipeline as an MCP server.**
*Pitch: "Claude Desktop or Cursor can call it as a research tool and get back a cited report with a grounding score."*
Expose `research(topic, mode)` and, with D1, `search_my_docs(query)`, using the official MCP Python SDK. Effort S (about half a day). On its own it is less distinctive now that MCP servers are common. Combined with D1, it becomes "ask your own docs from your IDE, with checked citations".

Smaller ideas I would not lead with:

- **Human-in-the-loop plan approval.** A LangGraph interrupt after the planner, so the user edits the questions before research starts. Half a day of work, and good in a customer demo, but it is not memorable alone. Worth adding to D1's UI.
- **A separate public leaderboard site.** D3 covers it with less maintenance.

---

## 5. Recommended plan

I recommend three bundles in this order. A comes first because it makes everything after it cheap to measure: at 240 s per run a 10-topic eval takes 40 minutes, and at about 50 s it takes about 8 minutes (estimate).

### Bundle A: fast and cheap (2 days)

Scope: E1 (direct API backend), E2 (parallel research), E3 (per-role routing), E6 (early stopping), E7 (stream writer tokens), plus per-stage timings and tokens in the `metrics` SSE event and in `scripts/measure.py`, so the section 1 table can be regenerated from any run.

Targets, measured with `scripts/measure.py` over 10 runs:

- p50 under 60 s, p95 under 90 s (baseline: 240 s and 269 s)
- cost under $0.05 per run (baseline: $0.63)
- first report text on screen within 20 s
- grounding no lower than the 0.59 baseline

CV bullets this makes true, with numbers filled in from the measurement:

- Cut p50 latency of a multi-agent research pipeline from 240 s to __ s and cost from $0.63 to $0.0__ per run, by replacing a CLI-wrapped LLM backend with direct API calls, parallel research fan-out and per-role model routing.
- Instrumented every agent stage with latency and token telemetry. It showed 96% of input tokens were framework context and a third of wall time was subprocess start-up, which set the optimisation order.
- Streamed writer output over SSE, so text appears after __ s instead of after the full 4-minute run.

### Bundle B: grounded and gated (3 days)

Scope: Q0 (free fixes), Q1 (page passages), Q3 (source scoring), Q2 (claim-level verification with quote check), Q4 with E8 (sentence-level repair with re-search), Q6 (50 hand-labelled claims), and D2 (CI eval gate).

Targets:

- mean citation grounding of 0.8 or more on the 10-topic eval (baseline: 0.59)
- the critic agrees with the hand labels on 85% or more of claims
- p50 stays under 60 s, cost stays under $0.05 per run
- the CI gate costs under $0.50 per PR run

CV bullets:

- Raised citation grounding of generated reports from 0.59 to 0.__ by moving evidence from search snippets to retrieved page passages and verifying each claim against an exact quote.
- Validated the LLM judge against 50 hand-labelled claims (__% agreement) before using it as the project's quality metric.
- Added an evaluation regression gate to GitHub Actions that fails any PR dropping grounding by more than 0.05 on a 10-topic benchmark, at about $0.__ per run.

### Bundle C: deploy it on your own docs (2 to 3 days)

Scope: D1 (bring your own sources plus the evidence view), D4 (MCP server), D3 (modes and the published trade-off table), with plan approval as an optional extra.

Targets:

- ingest a 200-page PDF set in under 60 s (estimate target, not measured)
- grounding of 0.8 or more on a 10-question eval written for that corpus
- the MCP tool works from Claude Desktop, with a recorded demo

CV bullets:

- Built a bring-your-own-sources mode: a client uploads PDFs or a docs site, and the agents research only that corpus, with every sentence linked to its source passage and verdict.
- Exposed the pipeline as an MCP server, so Claude Desktop and Cursor users call it as a cited research tool.
- Shipped fast, balanced and thorough modes, publishing the measured cost, latency and grounding of each.

### Fix before applying anywhere

Two README claims do not match the code or the measurements, and an interviewer who opens the repo will notice:

- "Produces 2,000+ word research reports." The measured reports were 770 to 901 words at brief depth [baseline]. Either measure detailed depth and quote that number, or change the claim.
- "Strict role boundaries are enforced via Pydantic structured outputs." The planner, researcher and writer return free text, parsed with regexes [code: `app/agents/planner.py`, `app/graph/pipeline.py`]. E9 and Q5 would make the claim true. Until then, the wording should change.

---

## Appendix: what I ran

- No paid API calls. No API key is configured on this machine for Anthropic, Gemini or OpenAI. Only `LLM_BACKEND` is set in the local `.env`.
- One instrumented pipeline run on the local Claude CLI subscription backend (`LLM_BACKEND=claude`, Sonnet), topic "What is GraphRAG?", brief depth, critic on. The CLI reported $0.673 API-equivalent. On the subscription, nothing was billed.
- The script wraps the existing code without changing it. It hooks `UsageCallback` to log per-call usage and timings, wraps `search_many` to time searches, and reads per-node times from `COMPILED_GRAPH.astream(stream_mode="updates")`. Calls are assigned to stages by time window. Run from the repo root:

<details>
<summary>profile_run.py</summary>

```python
"""One instrumented pipeline run: per-node wall time, per-LLM-call tokens (with cache split), search time."""
import asyncio, json, os, sys, time
os.environ["LLM_BACKEND"] = "claude"
sys.path.insert(0, os.getcwd())
from app import usage as U
from app.agents import researcher as R

T0 = time.perf_counter()
calls, searches = [], []
orig_start, orig_end = U.UsageCallback.on_chat_model_start, U.UsageCallback.on_llm_end

def on_start(self, serialized, messages, **kw):
    msgs = messages[0] if messages else []
    calls.append({"run_id": str(kw.get("run_id")), "t_start": time.perf_counter() - T0,
                  "own_prompt_chars": sum(len(str(m.content)) for m in msgs)})
    return orig_start(self, serialized, messages, **kw)

def on_end(self, response, **kw):
    rid = str(kw.get("run_id"))
    info = response.generations[0][0].generation_info or {}
    for c in calls:
        if c["run_id"] == rid:
            c.update(t_end=time.perf_counter() - T0, usage=info.get("usage"),
                     cost=info.get("total_cost_usd"), duration_api_ms=info.get("duration_api_ms"))
    return orig_end(self, response, **kw)

U.UsageCallback.on_chat_model_start = on_start
U.UsageCallback.on_llm_end = on_end

orig_many = R.search_many
async def timed_many(q, sources, max_per_source=4):
    t = time.perf_counter()
    out = await orig_many(q, sources, max_per_source)
    searches.append({"q": q[:80], "sources": sources, "s": round(time.perf_counter() - t, 2),
                     "n": {k: len(v) for k, v in out.items()},
                     "snippet_chars": [len(r.snippet) for v in out.values() for r in v]})
    return out
R.search_many = timed_many

from app.graph.pipeline import COMPILED_GRAPH

async def main(topic):
    U.start_run(0)
    state = {"topic": topic, "depth": "brief", "plan": [], "research_notes": [], "sources": [],
             "routing": [], "report": "", "use_opus_planner": False, "enable_critic": True,
             "critique_iterations": 0}
    nodes, last, final = [], time.perf_counter(), {}
    async for upd in COMPILED_GRAPH.astream(state, stream_mode="updates"):
        now = time.perf_counter()
        for name, st in upd.items():
            nodes.append({"node": name, "start": round(last - T0, 2), "end": round(now - T0, 2)})
            final.update(st or {})
        last = now
    return {"nodes": nodes, "calls": calls, "searches": searches,
            "critique": final.get("critique")}

if __name__ == "__main__":
    json.dump(asyncio.run(main(sys.argv[1])), open(sys.argv[2], "w", encoding="utf-8"),
              indent=2, default=str)
```

</details>

Usage: `python profile_run.py "What is GraphRAG?" run.json`. The raw JSON from my run is not committed. The per-call numbers are in the section 1 table.

Per-call detail from the run [profile]:

| Call | Wall s | API s | Cache read | Cache write | Output | Cost |
|---|---|---|---|---|---|---|
| planner | 13.2 | 4.5 | 0 | 23,857 | 168 | $0.092 |
| research q1 | 29.7 | 22.5 | 11,906 | 12,406 | 917 | $0.064 |
| research q2 | 19.2 | 12.0 | 11,993 | 12,422 | 462 | $0.057 |
| research q3 | 21.9 | 14.5 | 11,993 | 12,338 | 553 | $0.058 |
| research q4 | 17.2 | 9.8 | 11,993 | 12,247 | 390 | $0.055 |
| research q5 | 23.1 | 15.9 | 11,993 | 12,297 | 644 | $0.059 |
| writer | 33.5 | 22.4 | 11,906 | 14,188 | 1,154 | $0.074 |
| critic | 21.3 | 13.1 | 11,906 | 13,869 | 901 | $0.069 |
| repair | 26.2 | 18.6 | 11,906 | 13,788 | 1,761 | $0.082 |
| re-critique | 15.7 | 8.6 | 12,045 | 13,311 | 563 | $0.062 |

Uncached input was 3 tokens per call. Search per question took 1.78, 1.17, 1.39, 1.67 and 0.85 s. The final critique had 8 claims (7 partial, 1 unsupported), for a score of 0.44.
