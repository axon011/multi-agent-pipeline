# Claude CLI isolation, 2026-12-05

What one call through the local Claude CLI loads, with the CLI's defaults and
with the options from `app.config.claude_isolation_options()`.
Claude CLI 2.1.337, model `sonnet`, one call each, on the developer machine.
The counts come from the SDK's `init` message and the usage block of the
result. The committed probe is `scripts/cli_isolation_probe.py`.

| | Default | Isolated |
|---|---|---|
| Tools offered to the model | 189 | 0 |
| MCP servers | 21 | 0 |
| Plugins | 12 | built-in only |
| Hook events fired | 24 | 0 |
| Context tokens (input + cache read + cache write) | 46,488 | 973 |
| Personal memory tag in the reply | possible (seen on 2026-12-05) | none |

One real planner call through the isolated CLI: 6.1 s, 944 context tokens,
$0.007 API-equivalent. The per-stage profile in `docs/REDESIGN_PROPOSAL.md`,
taken before isolation, had the planner at about 13 to 15 s, 24k tokens and
$0.092.

Still present in an isolated call: the CLI's own environment block (working
directory, date, the logged-in account's email). `--bare` would remove it but
refuses subscription login.

One call per column, so treat the token counts as exact for these two calls
and the latency as indicative.
