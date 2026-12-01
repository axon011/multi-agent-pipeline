# Module review before the Cloud Run deploy

Status: review only, no code changes. Written 2026-12-01 on branch
`axon011/redesign-proposal-pipeline-plan` (draft PR #2), commit `86ba25e`.

This builds on [REDESIGN_PROPOSAL.md](REDESIGN_PROPOSAL.md) and does not repeat it.
The proposal looked at the pipeline as a whole. This file goes module by module and asks
one question of each: what must change before a stranger can use the public demo, and
what is worth doing after.

## How to read it

Sources for every claim, in brackets:

- **[code]** I read it in the file and line given. Line numbers are for commit `86ba25e`.
- **[probe]** I ran the module's own code offline with a fake LLM and fake search results.
  No network, no API calls, no cost. The probe scripts are not committed. Each probe is
  described next to its result, so it can be rerun.
- **[test]** `pytest tests/` on this machine: 66 passed in 3.71 s (Python 3.12 venv; CI uses 3.11).
- **[baseline]** and **[profile]** are the two measurement sources defined in the proposal.
- **Estimate** means not measured.

Tags on each improvement:

- **must before deploy**: a security, cost or correctness problem that the public demo would expose.
- **bundle A / B / C**: belongs to a bundle from the proposal. A is fast and cheap, B is grounded
  and gated, C is the bring-your-own-sources demo (now FastAPI's docs).
- **nice-to-have**: worth doing, not urgent.

Decisions already made that shape this review: keep the CrewAI engine; the bring-your-own-sources
demo uses FastAPI's documentation; no paid API key yet, one Gemini key arrives with the Cloud setup.

### Three things this review changes in the proposal

1. **The direct-API backend (E1) already exists for the cloud.** The Cloud Run setup uses Gemini
   through `ChatOpenAI` [code: `app/config.py:46-56`, `infra/terraform/main.tf:21-23`]. With no
   Anthropic key, Bundle A is mostly about measuring that path, adding timeouts, and making the
   CrewAI engine run on it. There is no SDK migration to do.
2. **The re-critique temperature bug only matters on Gemini.** On the Claude CLI backend,
   `get_llm()` ignores `temperature` entirely [code: `app/config.py:41-42`], so every role
   already ran at the CLI default in the baseline.
3. **A third of the "sources used" were never shown to any model.** See the researcher section.

---

## 1. Planner

**What it does today.** One LLM call turns the topic into a numbered list of 3 to 5 research
questions. Every non-empty line of the reply becomes a question.
Files: `app/agents/planner.py`, and `_parse_plan_output` in `app/crew/pipeline.py:110-115` for CrewAI.

**Problems.**

- Any preamble or sign-off line becomes a question. [probe] A reply of "Here is a research plan
  for the topic:", three numbered questions, and "Let me know if you want more depth." gave a plan
  of 5 entries. The researcher then runs a search and an LLM call for each of the two junk lines
  [code: `app/agents/planner.py:26-27`].
- Nothing caps the count. The profiled run produced 5 questions for a brief request [profile],
  and each question costs one LLM call.
- Depth reaches the model as a single word in the prompt and nowhere else
  [code: `app/agents/planner.py:8`; `grep depth app/` finds no other use]. So "brief" and
  "detailed" differ only in how the model reads that word.
- The output is free text parsed by line. The CrewAI copy uses a different filter (drops lines
  starting with `#` or `**Research`), so the two engines can produce different plans from the same reply.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Keep only lines that start with a number, strip the numbering, cap at 3 for brief and 5 for detailed. One shared parser for both engines. Test with the preamble reply above. | must before deploy | 1 h |
| Return the plan as JSON through structured output (proposal E9). Removes the parser. | bundle B | 2 h |
| Let the user edit the questions before research starts (LangGraph interrupt). | bundle C | 4 h |

**Interview question.** "Your planner returns free text. How do you know you got 3 to 5 questions?"
Honest answer: "Today I don't. Any line in the reply becomes a question, and an offline test showed
a chatty reply turning 3 questions into 5. The fix is a numbered-line parser with a hard cap, and
then structured output so the model has to return a list."

---

## 2. Router and source selection

**What it does today.** Regex rules on the question plus the topic pick sources from arXiv,
Wikipedia, GitHub, Hacker News and DuckDuckGo. DuckDuckGo is always added, and Wikipedia fills in
when fewer than two sources match. No LLM.
File: `app/tools/router.py`.

**Problems.**

- It can pick all five sources, not "2 to 4" as the README says. [probe]
  `route_sources("What is the latest research on the best API library?")` returned all five.
- FastAPI questions, the planned demo corpus, all fall through to the default. [probe]
  "How does FastAPI dependency injection work?", "How do I add OAuth2 password flow to a FastAPI app?"
  and "What changed in Pydantic v2 for FastAPI request validation?" each routed to
  `duckduckgo, wikipedia`. Nothing routes to official documentation, because there is no such source.
- Keyword rules match words, not intent. `\bAPI\b` sends any question that mentions an API to GitHub
  [code: `app/tools/router.py:31`], and `\b202[5-9]\b` sends any year to Hacker News
  [code: `app/tools/router.py:35`].
- Routing is tested on three hand-picked queries [code: `tests/test_pipeline.py:33-45`]. The eval's
  `routing_precision` runs the router on the topic alone, not on the planner's questions
  [code: `eval/metrics.py:100-113`], so it does not measure what production does.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Add a `docs` source backed by the local FastAPI index (section 4). Route to it first whenever a corpus is loaded, and fall back to the web only when it returns nothing. | bundle C | 2 h after the index exists |
| Score sources by how often they return usable results, and log zero-result rates per source. GitHub returned 0 for both its queries in the profile. | bundle B | 2 h |
| Fix the README claim to "2 to 5 sources". | must before deploy, part of the README item | in section 22 |
| Replace keyword rules with a one-call classifier only if the eval shows routing errors that cost grounding. No evidence of that yet. | nice-to-have | 3 h |

**Interview question.** "Why rules instead of letting the LLM choose sources?"
Honest answer: "Rules are free, fast and testable, and the choice of source mattered less than I
expected. In my profiled run DuckDuckGo carried every question and two of the routed sources
returned nothing. The bigger problem is that snippets are too thin to ground claims, whatever the
source. For the FastAPI demo the right answer is a local docs index that always comes first."

---

## 3. Researcher and search tools

**What it does today.** For each question it routes, runs the chosen searches in parallel, merges
up to 8 results, and makes one LLM call that writes a short cited answer. It then renumbers each
question's `[N]` markers into one global source list. Questions run in parallel on HTTP backends
and one at a time on the Claude CLI.
Files: `app/agents/researcher.py`, `app/tools/sources.py`, `app/tools/search.py`.

**Problems.**

- **The source list includes results no model ever saw.** Each question keeps up to 3 results per
  source, the LLM sees the first 8, but all of them go into `state["sources"]`
  [code: `app/agents/researcher.py:90`, `98`, `172-175`]. [probe] Two questions with 12 results each
  produced 24 sources, of which 16 were shown to the LLM. The UI lists all of them under
  "All Sources Used". The baseline runs reported 13 to 30 sources per report [baseline].
- **With no search results it still asks the LLM.** If every source returns nothing, the prompt
  contains `(no search results found)` and the model answers anyway [code: `app/agents/researcher.py:93-98`,
  `app/tools/search.py:91`]. [probe] One question with empty search made 1 LLM call and produced a
  note with no evidence. If DuckDuckGo blocks Cloud Run's IP range (not tested), every note would be like this.
- **GitHub and Wikipedia get the whole question as a query.** GitHub repository search gets the
  full question sorted by stars [code: `app/tools/sources.py:144-145`], Wikipedia gets it as
  `srsearch` [code: `app/tools/sources.py:108`]. In the profile GitHub returned 0 results for both
  its queries and Wikipedia 0 for two of three [profile]. Long natural-language queries are a
  likely cause. I have not tested that.
- The code comment says unauthenticated GitHub allows 60 requests per hour
  [code: `app/tools/sources.py:134`]. As far as I know GitHub's search API has its own, lower
  per-minute limit. Check GitHub's rate-limit docs before relying on either number.
- A failed question is dropped with a log warning and no event to the user
  [code: `app/agents/researcher.py:162-165`]. The report just has fewer sections.
- `run_researcher` (the sync wrapper) is unused. `grep` finds no caller, and calling
  `run_until_complete` on a running loop would raise [code: `app/agents/researcher.py:189-199`].
- DuckDuckGo snippets are not truncated [code: `app/tools/search.py:47`], other sources are cut to
  350 to 400 characters, and the critic cuts all of them to 300 [code: `app/agents/critic.py:96`].

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Skip the LLM call for a question with zero results, and emit a routing event saying so. | must before deploy | 0.5 h |
| Add to `sources` only the results the LLM was shown. | bundle B | 0.5 h |
| Build shorter queries for GitHub and Wikipedia: drop question words and stop words, keep nouns. Measure the zero-result rate before and after. | bundle B | 2 h |
| Cache search results by (source, query) for a day (proposal E4). Makes eval runs repeatable. | bundle B | 2 h |
| Send failed questions to the UI as a `research_failed` event. | nice-to-have | 0.5 h |
| Delete the unused sync wrapper. | nice-to-have | 0.1 h |

**Interview question.** "How do you stop the researcher from citing things it never read?"
Honest answer: "Partly. Citations get renumbered against the results the model saw, and markers
it invents are dropped. But I found the source list still held results the model never saw, about
a third in a probe, and that a question with no results still got an LLM answer. Both are small
fixes, and they matter more than prompt wording."

---

## 4. Evidence fetching

**What it does today.** Nothing. There is no page fetching. Every claim is checked against the
search snippet: arXiv abstracts cut to 400 characters, Wikipedia and GitHub to 350, Hacker News
"N points · M comments" [code: `app/tools/sources.py:86`, `124`, `170`, `205`].

**Problems.**

- Mean snippet length was 147 to 239 characters per question [profile]. The proposal shows this
  is the main reason grounding sits at 0.59.
- For the FastAPI demo, snippets from a web search about FastAPI are the wrong evidence. The answer
  is in the docs, and the pipeline has no way to read them.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Build the FastAPI corpus offline. The English docs are Markdown files in the FastAPI GitHub repo, so a script can read them from a pinned checkout instead of crawling the site. Split them into ~500-character passages by heading, store them in SQLite FTS5, and ship the database file in the image. No live crawling in the demo. Check the repo license and keep the link to each page. | bundle C | 6 h |
| A `docs` source that returns the top 5 passages by BM25 for a question, with the page URL and heading as title. | bundle C | 2 h |
| For web topics, fetch the top pages with httpx and a readability extractor, 3 s timeout, fall back to the snippet (proposal Q1). | bundle B | 6 to 8 h |
| One evidence length everywhere: whatever the researcher saw, the critic sees. | bundle B, part of Q0 | 0.5 h |

**Interview question.** "Why build the docs index offline instead of crawling at request time?"
Honest answer: "A public demo should not make a stranger's request depend on a third-party site,
and the docs change slowly. Building the index in CI from a pinned copy of the docs makes the
evidence repeatable, so the eval scores mean something. The cost is that the index is as old as
the last build, so I would show the docs version in the UI."

---

## 5. Writer

**What it does today.** One LLM call turns all research notes into a fixed Markdown layout:
executive summary, five key findings, two to three paragraphs of analysis, a conclusion. It is
told to keep the notes' `[N]` citations and add no new facts.
File: `app/agents/writer.py`.

**Problems.**

- The layout is fixed and depth never reaches the writer [code: `app/agents/writer.py:12-24`, `44`].
  Measured reports were 770 to 901 words [baseline], so the README's "2,000+ words" cannot happen
  with this prompt.
- The writer sees notes, not sources. It cannot check a citation it copies, and nothing stops it
  from writing a number that is not in the notes. The critic only notes "missing" for such a
  citation and the LLM can still call it supported (see section 6).
- On the cloud config, `LLM_MAX_TOKENS` is 1,200 per call [code: `infra/terraform/variables.tf:61-65`].
  The profiled writer call produced 1,154 output tokens on Sonnet [profile]. Gemini counts tokens
  differently, so this is not proof of truncation, but the writer sits at the cap.
- The writer adds roughly 15 to 35 s of the run on any backend (33.5 s in the profile). Nothing
  appears on screen until the whole run ends.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Read `finish_reason` on the writer's reply. If it hit the length cap, log it and mark the run. Covered by the shared truncation fix in section 6. | must before deploy | in section 6 |
| Stream writer tokens to the UI as a draft (proposal E7). | bundle A | 4 h |
| Writer only combines structured claims from the researcher (proposal Q5). | bundle B | 4 h |
| Pass depth to the writer with a word target, then measure detailed-depth length before quoting a number. | nice-to-have | 1 h |

**Interview question.** "Your README said 2,000-word reports. How long are they?"
Honest answer: "770 to 901 words in five measured runs. The writer prompt has a fixed layout and
never sees the depth setting, so that claim was wrong. I changed the README to the measured number."

---

## 6. Critic and repair loop

**What it does today.** It splits the report into sentences, keeps those with `[N]` markers,
and asks the LLM for a verdict per claim against the cited snippets. The score is supported = 1,
partial = 0.5, otherwise 0. If the score is under 0.75 and at least one claim is unsupported, a
repair call rewrites the whole report and the critic runs again, once.
File: `app/agents/critic.py`.

**Problems.** This is the number the demo shows visitors as "Citation grounding", so these matter.

- **A report with no citations scores 1.0.** [probe] A three-sentence report with no `[N]` markers
  returned score 1.0 with 0 verdicts and no LLM call [code: `app/agents/critic.py:147-149`, `161-162`].
- **Only the cited sentence is checked.** [probe] For "GraphRAG was invented by Google in 2019. It
  uses knowledge graphs [1].", `extract_claims` returned only the second sentence
  [code: `app/agents/critic.py:75-77`]. The verdict `no_citation` exists in the schema but the code
  never produces it.
- **A citation to a source that does not exist can pass.** [probe] "A is B [7]." with one source,
  and a model reply of "supported", scored 1.0. The prompt marks the citation as missing
  [code: `app/agents/critic.py:98-99`], but the code does not overrule the model.
- **A reply that is not pure JSON scores everything 0.5.** [probe] A reply with a sentence before
  the JSON array gave two "partial" verdicts and score 0.5 [code: `app/agents/critic.py:118-126`, `132`].
  It also never triggers repair, because repair needs an "unsupported" verdict.
- **Repair ignores partial claims.** [probe] Eight "partial" verdicts (score 0.5) returned `end`
  from `needs_repair` [code: `app/agents/critic.py:230`, `295-298`]. In the profile, 7 of 8 claims were partial [profile].
- **Repair will likely be cut off on the cloud config.** Repair returns the full report
  [code: `app/agents/critic.py:212`]. The profiled repair call wrote 1,761 output tokens [profile],
  and the cloud cap is 1,200 per call [code: `infra/terraform/variables.tf:61-65`]. The code does not check
  for truncation, so a cut-off report would replace the original and be shown as "after repair".
  Tokenizers differ, so confirm on the first Gemini runs. The gap is 47%, which is large.
- Re-critique after repair uses the repair LLM at temperature 0.4 [code: `app/agents/critic.py:270`, `280`].
  Only matters on HTTP backends (see the top of this file).
- The same critic-and-repair logic is written three times: the LangGraph nodes, the CrewAI pipeline
  [code: `app/crew/pipeline.py:190-222`] and the CrewAI streaming route
  [code: `app/routes/research.py:292-358`]. A fix in one place will miss the others.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Score honestly: every sentence in Key Findings and Detailed Analysis counts, uncited ones as `no_citation`; a citation index with no source is `unsupported` whatever the model says; a parse failure retries once, then marks the run `critic_failed` instead of scoring 0.5. Tests for each of the four probe cases above. | must before deploy | 3 h |
| Repair truncation: if the repair reply ends with `finish_reason == "length"`, keep the original report and record `repair_truncated`. Same check for the writer. Raise the cap for writer and repair only, for example 2,500 tokens, and keep 1,200 for the rest. | must before deploy | 1.5 h |
| One `critique_and_repair()` function used by all three call sites. | bundle A | 1.5 h |
| Claim-level check with an exact quote that code verifies, and sentence-level repair that also handles partial claims (proposal Q2, Q4, E8). | bundle B | 8 h |
| Hand-label 50 claims and measure critic agreement (proposal Q6). | bundle B | 4 h |

**Interview question.** "Who checks the checker?"
Honest answer: "At first nobody did, and when I tested the critic offline I found it gave a report
with no citations a perfect score and trusted citations to sources that did not exist. I fixed
those in code, because code can check them for certain. For the judgement calls I hand-labelled
claims and measured how often the critic agrees with me. Until that number exists I call the score
an LLM's opinion, not accuracy."

---

## 7. LangGraph engine

**What it does today.** A compiled `StateGraph` runs planner, researcher, writer and critic, with a
conditional edge to one repair pass. It is compiled once at import and streamed with
`astream(stream_mode="updates")` by the SSE route.
File: `app/graph/pipeline.py`.

**Problems.**

- The graph is a straight line with one branch. The fan-out over questions happens inside the
  researcher node with `asyncio.gather` [code: `app/agents/researcher.py:152-154`], so LangGraph
  and Langfuse see one researcher step, not five.
- Re-critique runs inside the repair node [code: `app/agents/critic.py:279-284`], so the UI shows
  no separate stage for it and it uses the wrong LLM (section 6).
- The planner and writer are sync functions that LangGraph runs in a thread. The researcher and
  critic push LLM calls to threads with `asyncio.to_thread` [code: `app/agents/researcher.py:117`].
  Threads keep running after a client disconnects (section 9).
- `_build_summary` and `_extract_key_findings` parse the report with regexes
  [code: `app/graph/pipeline.py:41-79`]. They work for the fixed layout and will break if the layout changes.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Use LangGraph's `Send` to run one research node per question. Each question becomes its own step in traces and in the UI. | bundle A | 3 h |
| Move re-critique to the critic node, looping through `needs_repair` under the token budget. | bundle B | 1.5 h |
| `stream_mode=["updates", "messages"]` for writer tokens (proposal E7). | bundle A | with E7 |
| Make the async nodes call `ainvoke` on HTTP backends and keep `to_thread` only for the Claude CLI. Calls then cancel when the request is cancelled. | bundle A | 2 h |

**Interview question.** "What does LangGraph give you here that a plain async function would not?"
Honest answer: "Today, not much: typed state, a conditional edge and per-node streaming. A 40-line
async function could do the same. It earns its place once each question is its own node, the
critic can loop under a budget, and a human can approve the plan mid-run. That is where I am taking it."

---

## 8. CrewAI engine

**What it does today.** CrewAI runs the planner and writer as Agents and Tasks. Research, critic
and repair reuse the LangGraph code. The LLM is a custom `BaseLLM` that wraps the Claude CLI.
Files: `app/crew/pipeline.py`, `app/crew/llm.py`.

**Problems.**

- **It cannot run in the cloud.** The bridge always builds a Claude CLI client
  [code: `app/crew/llm.py:28`], and the guards force `engine="langgraph"` in demo mode for that
  reason [code: `app/guards.py:349-358`]. Since you decided to keep CrewAI, the deployed demo
  currently shows one engine while the README headline says two, "selectable per request".
- Model labels are hard-coded to `claude-opus-4-6` and `claude-sonnet-4-5` in traces
  [code: `app/crew/pipeline.py:142`, `181`].
- The streaming route re-implements the whole CrewAI run, 146 lines
  [code: `app/routes/research.py:222-367`], next to `run_crew_pipeline`. Neither has a test.
- `import app.crew.pipeline` took 4.2 to 5.2 s on this machine against 2.9 s for `app.main`
  (two runs each, Windows, warm disk). It is imported lazily, so it only slows the first CrewAI request.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Make the bridge wrap whatever `get_llm()` returns, a LangChain chat model, instead of the Claude CLI. CrewAI then runs on Gemini, and the usage callback and token budget apply to it for free. Fix the model labels with `worker_model_label()`. | bundle A | 2 h |
| Move the streaming logic into an async generator in `app/crew/pipeline.py` that yields the same events. The route then only forwards events. | bundle A | 3 h |
| One SSE contract test that runs both engines with fakes and compares event sequences. | bundle A | 1.5 h |
| Allow `engine="crew"` in demo mode once the three items above are done. | bundle A | 0.25 h |

**Interview question.** "Why two orchestration frameworks in one project?"
Honest answer: "To compare them on the same task. They share the researcher and critic and differ
in planning and writing. What I learned is that CrewAI's role prompts add little here and
LangGraph's explicit state is easier to stream and test. I kept both because the comparison itself
is the point, and I am making CrewAI run on the same model so the comparison is fair."

---

## 9. API routes and streaming

**What it does today.** `POST /research/stream` returns Server-Sent Events: start, stage, plan,
routing, sources, research, critique, complete or error, then a metrics event. `POST /research/`
returns the final report. Both pass through the guards first.
Files: `app/routes/research.py`, `app/main.py`.

**Problems.**

- **A disconnect does not stop the work.** When the client goes away, the generator's `finally`
  records the run as aborted and releases the guard slot [code: `app/routes/research.py:157-160`].
  LLM calls already running in threads keep going, and their tokens land on a `RunUsage` object that
  nobody records again. So the daily spend undercounts, and more than `MAX_CONCURRENT_RUNS` runs'
  worth of calls can be in flight. The per-request token budget still bounds each orphan.
- No heartbeat. The stream is silent while a stage runs, up to 33.5 s for the writer in the profile.
  I have not seen this break, but some proxies close idle streams.
- The start event says `planner_model: "sonnet"` or `"opus"` on every backend, including Gemini
  [code: `app/routes/research.py:210`].
- CORS allows every origin [code: `app/main.py:21-26`]. Any website can call the API from its
  visitors' browsers. The per-IP limit applies per visitor, but the daily cap of 100 runs is shared.
- `@app.on_event("shutdown")` is deprecated and shows up as a warning in every test run
  [code: `app/main.py:31`, test].

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Add a deadline per run, for example `asyncio.timeout(300)`, so a stuck run fails cleanly before Cloud Run's 600 s limit. Covered with the timeout item in section 14. | must before deploy | in section 14 |
| On abort, keep the guard slot until the background calls finish and record their spend; or switch HTTP backends to `ainvoke` so cancellation stops them (section 7). | nice-to-have | 2 h |
| Send an SSE comment line every 15 s while a stage runs. | nice-to-have | 0.5 h |
| Report the real model in the start event. | nice-to-have | 0.25 h |
| Restrict CORS to the service's own origin. | nice-to-have | 0.25 h |
| Replace `on_event` with a lifespan handler. | nice-to-have | 0.25 h |

**Interview question.** "What happens when a user closes the tab halfway through a run?"
Honest answer: "The stream ends, the run is recorded as aborted and its slot is freed. The LLM
calls already in flight keep running in threads until they finish, and that spend is not counted
in the daily total. The per-request token budget bounds the loss, but the clean fix is native
async calls that cancel with the request."

---

## 10. Usage and cost accounting

**What it does today.** A LangChain callback on every LLM client adds each call's tokens to a
per-request `RunUsage` held in a ContextVar. It checks the token budget before each call. Cost is
the provider's reported cost when there is one (the Claude CLI), otherwise tokens times the
configured price.
File: `app/usage.py`.

**Problems.**

- **It fails open.** If a provider response carries no usage data, `extract_usage` returns zero
  tokens [code: `app/usage.py:129-133`], the run costs $0, and the daily spend cap never trips. I have
  not checked whether Gemini's OpenAI-compatible endpoint always returns usage. No run on it exists yet.
- The budget check runs before a call and compares tokens already used [code: `app/usage.py:73-78`],
  so the last call can overshoot by its own size. With a 1,200-token output cap that overshoot is small.
- Price defaults differ on purpose: $1 and $5 per million tokens in code [code: `app/usage.py:34-35`],
  $0.25 and $1.50 in Terraform [code: `infra/terraform/variables.tf:47-57`]. The Terraform values
  are the repo's assumption and the repo itself says to confirm them [code: `docs/DEPLOY.md`, step 3].
- The CrewAI bridge calls the inner model with `.invoke()` and therefore gets the callback
  [code: `app/crew/llm.py:57`, `app/config.py:66`]. Good, and worth a test, because CrewAI could
  change that path.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| If a call reports zero tokens, estimate from characters divided by 4, log a warning, and count it. Test with a fake response that has no usage. | must before deploy | 1.5 h |
| Confirm the Gemini model name and both prices on Google's pricing page and set them in `terraform.tfvars`. | must before deploy | 0.25 h |
| Per-stage tokens and timings in the metrics event (proposal Bundle A). | bundle A | 3 h |

**Interview question.** "How do you know what one run costs?"
Honest answer: "A LangChain callback counts tokens on every call and multiplies by the price I
configure, or uses the cost the provider reports. Two weak points: the price is a number I typed in,
and if a provider stopped returning usage the cost would read zero. I added a fallback estimate for
the second, and I check the price against the provider's page on each model change."

---

## 11. Guards

**What it does today.** With `DEMO_MODE=true`: at most 2 runs at once, 5 runs per IP per hour,
100 runs and $1 of spend per UTC day, topics up to 200 characters, brief depth, LangGraph engine,
critic on. The daily counters persist to a GCS object so scale-to-zero does not reset them.
File: `app/guards.py`.

**Problems.**

- The guards are well built and tested (11 tests [test]). The remaining gaps come from other modules:
  spend that is never reported (section 10), and orphan calls after a disconnect (section 9).
- The spend cap is checked only when a run is admitted [code: `app/guards.py:256`]. With 2 runs in
  flight, the day can end up to two runs over the cap. At the assumed Gemini price that is cents (estimate).
- The per-IP limiter lives in memory. The code marks this as a shortcut that is fine at one instance
  [code: `app/guards.py:300-303`], and Terraform pins one instance [code: `infra/terraform/main.tf:168-169`].
- Nothing filters prompt injection in search snippets. A page could tell the critic to mark
  everything "supported". The UI sanitises the output HTML (section 15), so this affects scores, not visitors' browsers.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Nothing new that must land before deploy. The cost items in section 10 cover the real risk. | | |
| Let the crew engine through once it runs on Gemini (section 8). | bundle A | 0.25 h |
| Quote-checked verdicts make injected "supported" verdicts fail in code (proposal Q2). | bundle B | in Q2 |
| Per-session upload limits for bring-your-own-docs, if uploads are ever public. With a prebuilt FastAPI index this is not needed. | bundle C | 2 h if needed |

**Interview question.** "What stops someone from running up your bill?"
Honest answer: "Five layers, in order: 2 concurrent runs, 5 per IP per hour, 100 per day, a $1 daily
spend cap persisted in GCS, and a token budget per request. Plus one Cloud Run instance and a billing
budget alert. The weak point is that the spend cap is only as good as the token counts, so I made
missing counts fall back to an estimate instead of zero."

---

## 12. Monitoring and alerts

**What it does today.** Each run writes one JSON log line. Six log-based metrics in Cloud Monitoring
turn it into time series, with a dashboard and two alerts: error rate above 20% in an hour and
median critic score below 0.5 in an hour. `/metrics` and `/monitor` show an in-memory window.
Files: `app/monitoring.py`, `app/static/monitor.html`, `infra/terraform/monitoring.tf`, `infra/terraform/alerts.tf`.

**Problems.**

- **The alerts will fire on single runs.** Both use a one-hour window and `duration = "0s"`
  [code: `infra/terraform/alerts.tf:27`, `39`, `73`, `79`]. With a few runs an hour, one failed run is a
  100% error rate, and one low-scoring run is the median. The profiled run scored 0.44 [profile],
  under the 0.5 threshold, while the baseline mean was 0.59.
- No alert says the demo is closed for the day. Rejected runs are counted but not alerted on.
- The `/monitor` window empties on every cold start. The code marks this as a shortcut
  [code: `app/monitoring.py:73-78`], and Cloud Monitoring keeps the history.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Alert on a 6-hour window, or only when at least 3 runs happened. Keep email off until this is done, so the first week does not train you to ignore alerts. | nice-to-have | 1 h |
| A log-based alert on "daily demo spend cap reached". | nice-to-have | 0.5 h |
| Track repair rate and `critic_failed` (section 6) as metrics. | bundle B | 1 h |

**Interview question.** "How would you know the demo is giving bad answers?"
Honest answer: "The critic's grounding score goes into the log line, becomes a Cloud Monitoring
metric, and has an alert. Two caveats: the critic is an LLM and needs its own validation, and at
demo traffic a one-hour median is a single run, so the alert window has to be longer than it is now."

---

## 13. Observability (Langfuse)

**What it does today.** Agents and LLM calls are wrapped in Langfuse spans and generations. The
critic score is attached to the trace. Without keys every helper is a no-op. Terraform keeps
Langfuse off by default [code: `infra/terraform/variables.tf:103-107`].
File: `app/observability.py`.

**Problems.**

- Trace name, tags and metadata are dropped. The Langfuse v4 wrapper forwards only `input` and
  `output` [code: `app/observability.py:133-137`], so `engine`, `tags=["langgraph"]` and the trace
  name set in `app/graph/pipeline.py:120-130` never arrive. You cannot filter traces by engine.
- Generations carry model, input summary and output, but no token usage. Nothing in `app/` passes
  usage to Langfuse, so Langfuse cannot show cost per call. Token totals arrive only as span metadata
  from `app/monitoring.py:139-148`.
- When enabled, every visitor's topic goes to Langfuse Cloud. The demo page does not say so.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Pass usage from `UsageCallback` to the current generation, and set trace name and tags with the Langfuse v4 API. | bundle A | 2 h |
| If Langfuse is turned on for the public demo, add one line to the page saying topics are logged. | nice-to-have | 0.25 h |
| Store the critic's per-claim verdicts on the trace so a low score can be read claim by claim. | bundle B | 1 h |

**Interview question.** "What do you look at in Langfuse when a report is bad?"
Honest answer: "The trace for that run: which questions the planner made, what each researcher call
saw and wrote, and the critic score. Today I also have to open the logs for tokens, because I was not
sending usage to Langfuse, and I found tags were being dropped by my wrapper after the v4 upgrade.
Both are on the list."

---

## 14. Config

**What it does today.** Environment variables choose the backend: `claude` for the CLI, anything
else for an OpenAI-compatible endpoint. It builds the LLM clients with the usage callback and an
optional output cap.
File: `app/config.py`.

**Problems.**

- **No timeout on LLM calls.** `ChatOpenAI` gets no `timeout` or `max_retries`
  [code: `app/config.py:49-56`], so the OpenAI client defaults apply: 600 s read timeout and 2 retries
  (read from the installed `openai` 2.36.0). One hung call can hold one of the two run slots until
  Cloud Run kills the request at 600 s [code: `infra/terraform/main.tf:161`].
- The planner uses the Claude CLI whenever `claude` is on PATH, even when `LLM_BACKEND` points
  elsewhere [code: `app/config.py:76-77`]. A local run meant to measure the Gemini setup would
  silently plan with Claude.
- On the CLI backend, `temperature` and `LLM_MAX_TOKENS` are ignored [code: `app/config.py:41-42`, `59-66`].
- The local default endpoint is Z.ai's GLM [code: `app/config.py:12-13`]. That is fine, but the cloud uses
  Gemini, so local and cloud defaults differ.
- One model for every role. Per-role routing (proposal E3) has nowhere to plug in.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| `timeout=60, max_retries=1` on `ChatOpenAI`, plus a whole-run deadline in the route (section 9). Test that a slow fake model raises. | must before deploy | 1 h |
| Planner follows `LLM_BACKEND` unless `PLANNER_BACKEND` says otherwise. | bundle A | 0.5 h |
| Per-role model and max-tokens settings (writer and repair need more than 1,200). | bundle A | 2 h |
| Default the local example `.env` to Gemini so local runs match the cloud. | nice-to-have | 0.25 h |

**Interview question.** "What happens if the model provider hangs?"
Honest answer: "Before this review, the client waited up to 600 seconds and retried twice, longer
than Cloud Run's request limit, while holding one of only two demo slots. Now each call times out
after 60 seconds with one retry, and the whole run has a deadline under Cloud Run's."

---

## 15. Demo UI

**What it does today.** One static page sends the topic, reads the SSE stream, shows stages, plan,
routing and sources as they arrive, and renders the report as Markdown with the grounding score and
run metrics. In demo mode it hides engine and Opus controls and shows the limits.
Files: `app/static/index.html`, `app/static/monitor.html`.

**Problems.**

- Report HTML is sanitised with DOMPurify before `innerHTML` [code: `app/static/index.html:821`]. Good.
- Both libraries load from jsDelivr without `integrity` hashes [code: `app/static/index.html:10`, `12`].
  If that CDN served a changed file, it would run on the demo page.
- Source links are HTML-escaped but their scheme is not checked [code: `app/static/index.html:773`, `803`, `857`].
  URLs come from search APIs, so a `javascript:` link is unlikely but not blocked.
- The page shows one grounding number. It does not show which claims failed, and `[N]` markers are
  plain text, not links to the source.
- Nothing appears for the whole run on the CLI backend; on Gemini this is not measured.
- If the demo uses a Gemini free-tier key, check Google's terms on how free-tier prompts may be used,
  and say so on the page.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Add `integrity` and `crossorigin` to both script tags. | nice-to-have | 0.25 h |
| Allow only `http` and `https` source links. | nice-to-have | 0.25 h |
| Link `[N]` to the source and show each claim's verdict on hover, with removed sentences struck through (proposal D1). | bundle C | 6 h |
| Draft text while the writer streams, marked "verified" after the critic (proposal E7). | bundle A | with E7 |
| One line on what happens to the topic text. | nice-to-have | 0.25 h |

**Interview question.** "The report comes from an LLM that read web pages. Why is it safe to render?"
Honest answer: "The Markdown goes through marked and then DOMPurify before it touches the DOM, and
every other field is escaped. Two gaps I found: the scripts load from a CDN without integrity hashes,
and source links are not limited to http and https. Both are one-line fixes."

---

## 16. Eval harness and measurement script

**What it does today.** `python -m eval.run` runs 10 topics and scores six metrics per topic.
`scripts/measure.py` sends real requests through `/research/stream` and writes the tables in `measurements/`.
Files: `eval/`, `scripts/measure.py`.

**Problems.**

- `citation_validity` returns 1.0 when a report has no citations [code: `eval/metrics.py:68-69`],
  the same blind spot as the critic.
- `routing_precision` routes the topic, not the planner's questions [code: `eval/metrics.py:100-113`].
- No eval output is committed. The only quality numbers are the five baseline runs [baseline].
- Search results are live, so two eval runs differ even with the same model.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| A 10-question FastAPI eval set with expected doc pages, scored on whether the right page was cited. | bundle C | 3 h |
| Recorded search results for repeatable eval runs (with the cache in section 3). | bundle B | 2 h |
| Count uncited reports as 0 in `citation_validity`. | bundle B | 0.25 h |
| Run `measure.py` 5 times against the deployed service and fill the README's cloud row. | must before deploy, after the first deploy | in the checklist |

**Interview question.** "How do you evaluate a system whose output is a free-text report?"
Honest answer: "Three layers. Free checks in code: do the citations point at real sources. An LLM
judge per claim, which is the critic. And a small hand-labelled set to measure how far the judge can
be trusted. I only have the first two today. For the FastAPI demo I can do better, because each
question has a known right page in the docs."

---

## 17. Tests

**What it does today.** 66 tests in 9 files, all offline with fakes. They pass in 3.71 s here [test].
Counts: critic 13, eval metrics 14, guards 11, pipeline 8, API 6, usage 6, researcher 3, monitoring 3, measure 2.

**Problems.**

- Nothing tests the planner's parsing, the writer, the CrewAI engine, the CrewAI streaming route
  (146 lines), the search clients, or the observability wrapper.
- No test pins the critic's behaviour on the four probe cases in section 6.
- No coverage number. `pytest-cov` is not installed, so I did not measure one.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Tests that come with each must-fix: planner parse, empty search, critic cases, truncation, zero usage, timeout. | must before deploy | included in each item |
| SSE contract test across both engines (section 8). | bundle A | in section 8 |
| Recorded HTTP fixtures for each search client, using `httpx.MockTransport`. | bundle B | 2 h |
| `pytest-cov` in CI with the number in the job summary. No threshold yet. | nice-to-have | 0.5 h |

**Interview question.** "How do you test code that calls an LLM?"
Honest answer: "Unit tests replace the LLM with a fake that returns fixed text, so they test my
parsing, scoring and control flow, not the model. Model quality is the eval's job. The bugs in this
review were all in my code around the model, and every one showed up with a fake model in under a second."

---

## 18. CI

**What it does today.** On pull requests: pytest, `terraform fmt` and `validate`, and a Docker build
with a `/health` and `/metrics` smoke test. On main: the same tests, then build, push and deploy to
Cloud Run with keyless auth, then a `/health` and `/config` check.
File: `.github/workflows/ci.yml`.

**Problems.**

- The post-deploy check never runs the pipeline [code: `.github/workflows/ci.yml:101-106`]. A wrong model
  name or a revoked key deploys green.
- Dependencies are not locked [code: `requirements.txt`]. The deploy job resolves versions again at
  build time, so the deployed image can differ from what the tests ran on.
- No lint or type check.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| After deploy, run one brief pipeline request and fail the job if it does not complete. One run per deploy, cents at most at the assumed Gemini price (estimate). | bundle A | 1 h |
| A lock file (`pip-compile` or `uv lock`) used by both CI and the Dockerfile. | nice-to-have | 1 h |
| `ruff check` as a job. | nice-to-have | 0.5 h |
| Eval regression gate (proposal D2). | bundle B | 4 h |

**Interview question.** "How do you know a deploy works?"
Honest answer: "Today, only that the container starts and answers `/health`. That would not catch a
wrong model name. I'm adding one real request after each deploy, which costs a cent or less, and an
eval gate on pull requests later."

---

## 19. Terraform

**What it does today.** Creates the APIs, image registry with cleanup, secrets, a runtime service
account, the guard-state bucket, the Cloud Run service at 0 to 1 instances, keyless GitHub deploy
access limited to main, log-based metrics, the dashboard, alerts and an optional billing budget.
Files: `infra/terraform/`.

**Problems.**

- The default model `gemini-3.1-flash-lite` and its prices are assumptions the repo asks you to
  confirm [code: `infra/terraform/variables.tf:41-57`, `docs/DEPLOY.md`]. A wrong price means a wrong spend cap.
- `llm_max_tokens = 1200` is too low for repair (section 6).
- The alert settings in section 12.
- State is local, which the code marks as a shortcut [code: `infra/terraform/versions.tf`].
- The rest checks out: one instance, scale to zero, secrets from Secret Manager, deploy access limited to main.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Confirm model name and prices (same item as section 10). | must before deploy | in section 10 |
| Per-role token caps as variables, once config supports them. | bundle A | 0.5 h |
| Alert windows (section 12). | nice-to-have | in section 12 |
| A Cloud Storage bucket for state when CI or a second machine runs Terraform. | nice-to-have | 0.5 h |

**Interview question.** "Why is max instances 1?"
Honest answer: "It is a hard ceiling on compute cost, and the rate limiter and concurrency gate live
in memory, so they are only correct with one instance. If traffic grew I would move the counters to
Redis first and only then raise the limit."

---

## 20. Docker and other deploy files

**What it does today.** A `python:3.11-slim` image installs `requirements.txt`, copies `app/`, runs as
a non-root user, and starts uvicorn on `$PORT`. `docker-compose.yml` is for local runs. `fly.toml` is
an older deploy target.
Files: `Dockerfile`, `docker-compose.yml`, `fly.toml`, `.dockerignore`.

**Problems.**

- The image installs pytest and pytest-asyncio [code: `requirements.txt:15-16`] and
  `langchain-claude-code` [code: `requirements.txt:7`], none of which the cloud uses. The Terraform comment
  calls the image large [code: `infra/terraform/main.tf:65`]. Docker was not running here, so I did not measure the size.
- `import app.main` took 2.9 s locally (two runs). On Cloud Run's 1 vCPU, cold start is not measured.
- `fly.toml` sets no `DEMO_MODE` [code: `fly.toml:19-21`]. A `fly deploy` would put the app online
  with every guard off. The README says it is not maintained.
- `crew_smoke_test.py` and `bench_one_shot.py` sit in the repo root. The second mentions a
  "60% / 2x / 3x claim" in its docstring that nothing else in the repo backs.

**Improvements.**

| Improvement | Tag | Effort |
|---|---|---|
| Delete `fly.toml`, or set `DEMO_MODE = "true"` in it. | nice-to-have | 0.1 h |
| Split `requirements.txt` into runtime and dev files. Leave `langchain-claude-code` out of the image. | nice-to-have | 0.5 h |
| Measure image size and cold start after the first deploy and write them in the README. | bundle A | 0.5 h |
| Move the two root scripts into `scripts/`, or delete them. | nice-to-have | 0.25 h |

**Interview question.** "How did you keep the container safe?"
Honest answer: "Slim base image, non-root user, no secrets in the image or in Terraform state, the key
comes from Secret Manager at runtime, and CI deploys with short-lived OIDC credentials. What I have not
done is lock dependencies or scan the image, and I still ship test packages in it."

---

## 21. Pre-deploy checklist

The must-fix items in the order I would do them. Cheap and blocking first.

| # | Item | Section | Effort |
|---|---|---|---|
| 1 | Confirm the Gemini model name and prices, set them in `terraform.tfvars` | 10, 19 | 0.25 h |
| 2 | LLM call timeout (60 s, 1 retry) and a whole-run deadline under 600 s | 14, 9 | 1 h |
| 3 | Zero-usage fallback so the spend cap cannot read $0 | 10 | 1.5 h |
| 4 | Planner keeps only numbered lines and caps the count | 1 | 1 h |
| 5 | Skip the research LLM call when a question has no results | 3 | 0.5 h |
| 6 | Critic: count uncited sentences, fail missing sources, retry parse failures | 6 | 3 h |
| 7 | Truncation check on writer and repair, and a higher cap for those two | 6, 5 | 1.5 h |
| 8 | Fix the README claims listed below | 22 | 1 h |
| 9 | After the first deploy and before sharing the URL: 5 runs of `scripts/measure.py` against the service. Confirm DuckDuckGo works from Cloud Run, tokens are not zero, no repair is truncated. Fill the README's cloud row. | 16 | 0.5 h |
| | **Total** | | **10.25 h** |

Items 2 to 7 each ship with the test named in their section.

## 22. README claims the code does not back

| README says | What the code or measurement shows |
|---|---|
| "Strict role boundaries are enforced via Pydantic structured outputs" (lines 10-11, 55-61) | Planner, researcher and writer return free text parsed with regexes [code: `app/agents/planner.py:26`, `app/graph/pipeline.py:41-79`]. Pydantic models wrap the final report only. |
| "Produces 2,000+ word research reports" (line 14) | 770 to 901 words in all five measured runs [baseline]. The writer never sees depth (section 5). |
| "Deployed as an async FastAPI service with ... CI/CD" (lines 16-18) | Line 4 of the same README says it is not deployed yet. |
| Citations "are array indices into a structured-output Pydantic list, which makes them tamper-evident" (lines 69-72) | Citations are `[N]` text matched by regex. A missing index can still be judged supported (section 6). |
| "The Researcher cannot fabricate sources" (lines 57-58) | Source URLs do come from search, but the source list includes results no model saw, and a question with no results still gets an LLM answer (section 3). |
| The critic "audits every citation" with verdicts including `no_citation` (lines 11, 30-32) | Only sentences with a citation are checked. `no_citation` is never produced (section 6). |
| Repair "rewrites only the flagged claims" (line 36) | Repair returns a full rewrite of the report [code: `app/agents/critic.py:212`]. It wrote 1,761 tokens in the profile. |
| The router "picks 2–4 sources" (line 64) | It can pick all 5 (probe in section 2). |
| Two engines "selectable per request" (lines 8-10, 39-41) | True locally. In the cloud demo the guards force LangGraph, because CrewAI needs the Claude CLI (section 8). Line 318 says so, the headline does not. |
| "Planner runs on Claude ... Researcher and Writer run on a cheaper model" (lines 73-76) | In the cloud there is no Claude CLI, so the planner runs on the same Gemini model [code: `app/config.py:76-78`]. |
| Langfuse captures "every agent and LLM call" with routing decisions and metadata (lines 89-91) | Spans are created, but trace tags and metadata are dropped by the v4 wrapper [code: `app/observability.py:133-137`], and Langfuse is off in the default Terraform config. |

## 23. Where the biggest gains are

1. **Critic and repair loop.** It produces the number the demo shows. Today it scores uncited
   reports 1.0, and repair skips the most common verdict (partial). On the cloud token cap, repair
   will likely cut reports off. Must-fix work here is 4.5 h.
2. **Evidence fetching.** The root cause of 0.59 grounding is 150 to 240-character snippets. The
   FastAPI docs index replaces snippets with real passages for the demo, and is the core of Bundle C.
3. **Researcher and search tools.** A third of listed sources were never read by a model, empty
   searches still produce notes, and GitHub and Wikipedia often return nothing for full questions.
   The fixes are small, and both quality and the honesty of the source list depend on them.
