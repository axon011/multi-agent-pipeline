# Measurement: local-claude-cli-isolated

- when: 2026-12-05T22:11:29+00:00
- target: `http://localhost:8011`
- model: `claude-sonnet` (backend `claude`)
- runs: 5 (5 ok, 0 failed), sequential

| metric | value |
|---|---|
| latency p50 | 44.3 s |
| latency p95 | 66.5 s |
| cost per run (mean) | $0.1669 |
| tokens per run (mean) | 32,830 |
| critic grounding score (mean) | 0.84 |

| topic | status | latency s | LLM calls | tokens | cost $ | critic |
|---|---|---|---|---|---|---|
| What is GraphRAG? | ok | 41.6 | 6 | 28,247 | 0.1413 | 0.97 |
| History of vector databases | ok | 50.7 | 6 | 33,458 | 0.1728 | 0.75 |
| State of the art transformer architectures for long-context  | ok | 44.3 | 6 | 32,487 | 0.1614 | 0.82 |
| Recent advances in RLHF and DPO for alignment | ok | 44.0 | 6 | 29,298 | 0.1493 | 0.79 |
| Best open-source vector database libraries | ok | 66.5 | 8 | 40,659 | 0.2097 | 0.88 |
