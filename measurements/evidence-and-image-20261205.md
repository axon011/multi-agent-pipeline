# Page reading and image size, 2026-12-05

## Page reading (app/evidence), live, no LLM

Two questions run through `gather_evidence` against the live web from the
developer machine. A sample of two, to confirm the path works end to end. It
says nothing about fetch success rates in general.

| Question | Time | Pages read | Evidence per result |
|---|---|---|---|
| A LoRA fine-tuning question (web results and arXiv) | 3.3 s | 5 of 6 | 1,300 to 2,700 characters, up from 200 to 450 character snippets |
| An HNSW question (Wikipedia extracts API) | 1.8 s | count not recorded | page text instead of the search excerpt |

Hosts fetched in this sample: arxiv.org, sebastianraschka.com and the
Wikipedia API. All answered.

Not measured: fetch success rate per domain over a real set of runs (the
counters exist in `FetchStats`), and how often arXiv PDFs exceed the 2 MB cap.

## Docker image size

Local `docker build` of the same Dockerfile on two commits. Sizes from
`docker image inspect` (`Size`) and `docker image ls`.

| Commit | Content size | Shown by `docker image ls` |
|---|---|---|
| `620015c` (before the redesign) | 558,467,185 bytes | 2.11 GB |
| `3810d1f` (with trafilatura, readability-lxml, PyMuPDF 1.x) | 588,306,302 bytes | 2.22 GB |

The evidence packages add about 30 MB to the content size (5%). PyMuPDF is
pinned below 2.0: version 2.2 pulls onnxruntime and a layout model, about
165 MB more in a local install.
