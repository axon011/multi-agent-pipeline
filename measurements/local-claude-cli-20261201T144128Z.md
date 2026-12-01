# Measurement: local-claude-cli

- when: 2026-12-01T15:00:39+00:00
- target: `http://localhost:8765`
- model: `claude-sonnet` (backend `claude`)
- runs: 5 (5 ok, 0 failed), sequential

| metric | value |
|---|---|
| latency p50 | 239.8 s |
| latency p95 | 269.0 s |
| cost per run (mean) | $0.6262 |
| tokens per run (mean) | 259,207 |
| critic grounding score (mean) | 0.59 |

| topic | status | latency s | LLM calls | tokens | cost $ | critic |
|---|---|---|---|---|---|---|
| What is GraphRAG? | ok | 239.8 | 10 | 275,896 | 0.6593 | 0.55 |
| History of vector databases | ok | 246.2 | 10 | 281,673 | 0.6853 | 0.62 |
| State of the art transformer architectures for long-context  | ok | 182.1 | 8 | 224,240 | 0.5195 | 0.62 |
| Recent advances in RLHF and DPO for alignment | ok | 214.5 | 8 | 228,329 | 0.5544 | 0.58 |
| Best open-source vector database libraries | ok | 269.0 | 10 | 285,898 | 0.7124 | 0.58 |
