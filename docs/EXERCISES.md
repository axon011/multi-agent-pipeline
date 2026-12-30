# Hands-on exercises

Tasks to do yourself after reading `docs/LEARNING.md`. Exercises 1 to 3 go
with Part 1 (monitoring, alerting, infrastructure). Exercises 4 to 12 go with
Part 2, one per pipeline module. Exercise 13 is a second one for module 6. None of them is done in the repo, on purpose.

For the Part 2 exercises, write the test first and watch it fail. Run one test
file with `pytest tests/test_router.py -q`. No exercise needs an API key.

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
1. `terraform apply`, then run two or three tasks on the deployed service (once you have deployed it; nothing is deployed today).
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
- Put the threshold back to `0.5` when done.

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

---

## Exercise 4. Module 0: prove the isolation still holds

`claude_isolation_options()` lists what the CLI may not load. A future SDK
version could rename an option and silently let your settings back in.

**Goal.** `scripts/cli_isolation_probe.py` prints what one call loads. Make
it exit non-zero when the isolated run lists any tool, MCP server or hook
event, so it can serve as a check before a local measurement.

**Hints.**
- `tests/test_config.py` shows which options are set. It cannot check what the
  real CLI does with them. The probe can.
- The counts are already in the dict that `probe()` returns.

**How to check it worked.** Remove `"setting_sources": []` from
`claude_isolation_options()` for a moment. The script must fail. Put it back.

---

## Exercise 5. Module 1: add a `comparison` hint to the plan

Questions with intent `comparison` ("X vs Y") name two things, but the plan has
one `entities` list and the coverage check treats them as one group.

**Goal.** The planner returns `compare: ["X", "Y"]` for comparison questions,
and `normalise_item` drops the field for every other intent.

**Hints.** `PlannedQuestion` in `app/models/schemas.py`, `PLAN_SYSTEM` and
`normalise_item` in `app/agents/planner.py`. Keep validation loose: a missing
or malformed `compare` must not reject the plan.

**How to check it worked.** Two tests in `tests/test_planner.py`: a reply with
`compare` on a comparison question keeps it, and a reply with `compare: "X"`
(a string) on a `paper` question still parses and has no `compare`.

---

## Exercise 6. Module 2: add a source to the router

**Goal.** Add `stackoverflow` as a routable source for intent `how-to` with
keywords such as `error`, `exception`, `traceback`. Do not write the search
client yet.

**Hints.** `INTENT_TABLE` and `KEYWORDS` in `app/tools/router.py`. Look at how
`route()` caps the result at 3 and always keeps web search.

**How to check it worked.** A test: "Why does asyncio raise RuntimeError: event
loop is closed?" with intent `how-to` routes to `stackoverflow`, and "What is
LoRA?" with intent `definition` does not. Then run the whole router test file.
If an existing test fails, your keywords are too broad.

---

## Exercise 7. Module 3: tune the coverage check

`MIN_ENTITY_PASSAGES = 2` decides when the researcher widens to another source.

**Goal.** Find out how often widening happens and whether it helps.

**Hints.**
- Each question's routing entry has `widened_to` and `results`. The stream
  sends it in the `question` event.
- Run 5 topics locally with `LLM_BACKEND=claude` and count: questions widened,
  and how many of those got at least one extra result.

**How to check it worked.** You can state "widening fired on N of M questions
and added results in K". If K is near zero, propose a change and say what you
would measure to accept it.

---

## Exercise 8. Module 4: report fetch success per domain

`FetchStats` in `app/evidence/fetch.py` counts ok and failed fetches per host
with reasons, but nothing shows it.

**Goal.** Add the per-host counts of the current process to `/metrics`.

**Hints.** `get_fetcher().stats`, and `app/main.py` for the `/metrics` route.
Keep at most the 20 hosts with the most requests so the payload stays small.

**How to check it worked.** A test with `httpx.MockTransport`: fetch one page
that works and one that returns 403, then assert the snapshot shows one `ok`
for the first host and one `failed` with its reason for the second. This number
decides whether a hosted reader is worth adding, so it has to be right.

---

## Exercise 9. Module 5: make the word target visible

The writer gets a word target per depth, but nothing checks the result.

**Goal.** Add a flag `writer_short` when the report has under 60% of the
target words.

**Hints.** `DEPTH_TARGETS` and `result_from_reply` in `app/agents/writer.py`.
The no-notes report must not get the flag.

**How to check it worked.** Tests: a 100-word report at brief depth gets the
flag, a 400-word one does not, and the `no_research_notes` case does not.

---

## Exercise 10. Module 6: label 20 claims and score the cascade

The thresholds in `app/agents/verify.py` are guesses.

**Goal.** A file `eval/claims.jsonl` with 20 claims you labelled by hand
(`claim`, `evidence`, `label`: supported, partial or unsupported), and a script
that prints how often `check_in_code` agrees with you.

**Hints.**
- Take claims and evidence from real runs: the `complete` event has
  `critique.verdicts` and each source's `evidence`.
- Include hard cases: a right claim with a wrong number, a paraphrase, a claim
  that mixes two sources.
- `check_in_code` returns `None` when it is unsure. Count those apart, they go
  to the judge.

**How to check it worked.** The script prints agreement, the share left to the
judge, and every disagreement. A "supported" from code on a claim you labelled
unsupported is the dangerous kind. If you find one, write it as a failing test
in `tests/test_critic.py` before changing a threshold.

---

## Exercise 11. Module 7: add a node

**Goal.** A node `outline` between `researcher` and `writer` that writes a
list of section headings into the state, without an LLM call (for example one
heading per answered question).

**Hints.** `build_graph` in `app/graph/pipeline.py`, a new key in
`PipelineState`, and a label in `STAGE_LABELS` in `app/events.py`.

**How to check it worked.** `tests/test_engines.py` must fail first: the
contract test compares both engines, and the CrewAI engine does not emit your
node yet. Add the same step to `crew_updates` and watch it pass. That failure
is what the test is for.

---

## Exercise 12. Module 8: add a field to an event

**Goal.** The `sources` event also reports how many distinct domains the
sources come from.

**Hints.** `events_for_update` in `app/events.py`, and `domain_of` in
`app/agents/verify.py`. Then show the number in the Sources panel of
`app/static/index.html`.

**How to check it worked.** One change in `app/events.py` shows up for both
engines, with no edit in `app/graph/` or `app/crew/`. Add an assertion to
`test_both_engines_emit_the_same_event_sequence_and_report`.

---

## Exercise 13. Module 6: catch swapped names

The code check compares words, not their order. The source "Hamburg beat Berlin
in the final" makes it pass the sentence "Berlin beat Hamburg in the final".

**Goal.** `check_in_code` returns `None` when the sentence and the quote have
the same names in a different order, so the judge decides.

**Hints.**
- `names_in` in `app/agents/verify.py` returns a set, which has no order. It
  also skips the first word of a sentence, so it misses "Berlin" here.
- Look at how `is_negated` is used in `check_in_code`. Your check goes next to
  it, and it also must not return "unsupported" by itself.
- "Hamburg lost to Berlin" has the names in another order and is still right.
  That is why the judge decides.

**How to check it worked.** Write the Berlin and Hamburg test first and watch it
fail. Then add one with the same order on both sides, which code must still
settle. Count how many existing tests now need a judge call. It should be none.
