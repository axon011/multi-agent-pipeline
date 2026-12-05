# Measurement: local-claude-cli-isolated-crew

- when: 2026-12-05T22:13:31+00:00
- target: `http://localhost:8011`
- model: `claude-sonnet` (backend `claude`)
- runs: 2 (2 ok, 0 failed), sequential

| metric | value |
|---|---|
| latency p50 | 45.3 s |
| latency p95 | 62.7 s |
| cost per run (mean) | $0.1707 |
| tokens per run (mean) | 33,114 |
| critic grounding score (mean) | 0.84 |

| topic | status | latency s | LLM calls | tokens | cost $ | critic |
|---|---|---|---|---|---|---|
| What is GraphRAG? | ok | 45.3 | 6 | 29,139 | 0.1474 | 0.86 |
| History of vector databases | ok | 62.7 | 7 | 37,088 | 0.1939 | 0.82 |
