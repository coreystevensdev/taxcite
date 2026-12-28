# Detailed engineering reference

![CI](https://github.com/coreystevensdev/taxcite/actions/workflows/tests.yml/badge.svg)
![294 tests](https://img.shields.io/badge/tests-294-brightgreen)

[Live demo](https://taxcite.coreystevens.dev/) presents the recorded 50-question evaluation. See the [main README](README.md) for the project overview and setup.

## Overview

Ask a US tax question, get an answer that names the IRS publication and page it came from, so you can go read the source yourself rather than trusting the model.

It is a retrieval-augmented generation pipeline over 14 IRS publications, with a human approval step before an answer is generated. The recorded evaluation measures RAG quality: a Ragas harness scores faithfulness, answer relevancy and context precision over 50 questions, and the per-question scores are committed alongside the aggregates. 294 tests (pytest).

## Engineering at a glance

- RAG over 14 IRS publications; pgvector retrieval and cross-encoder reranking (24 to 8).
- LangGraph human approval before generation; structured publication and page citations.
- Reported 50-question evaluation: 0.959 faithfulness, 0.865 context precision, 0.646 answer relevancy.
- [Per-question results](eval/report.json) document quality and trade-offs.

## Problem

IRS publications can be lengthy, cross-referenced documents. TaxCite retrieves relevant excerpts to support research in a defined corpus.

## Solution

A retrieval-augmented generation pipeline that ingests 14 IRS publications into a pgvector index, embeds queries with Voyage AI, retrieves the most relevant passages, and asks Claude to answer with inline citations. Generated answers request publication and page references for review. Citations are model-produced, not independently authenticated; empty retrieval and rejected reviews return no citations.

## Architecture

```mermaid
flowchart TD
    A["POST /ask"] --> B["retrieve\nembed query via Voyage AI voyage-3.5-lite\npgvector cosine search, 24 candidates\nrerank-2 cross-encoder narrows to 8"]
    B -->|empty| C["No relevant excerpts found"]
    B -->|chunks found| D["human_review\ninterrupt(): graph pauses\nclient receives thread_id + chunks_preview"]
    D -->|approved: false| E["Review cancelled"]
    D -->|approved: true| F["generate_answer\nClaude claude-sonnet-4-6\nforced submit_answer tool call"]
    F --> G["{status: complete, answer,\ncitations: [{pub_id, first_page, last_page}]}"]
```

The LangGraph state machine has five nodes with two conditional edges. `retrieve` routes to `human_review` when chunks are found, or `no_documents` when the corpus has nothing. `human_review` calls `interrupt()` to pause the graph for human approval of the retrieved excerpts; the graph saves its checkpoint to `MemorySaver`, the server returns an intermediate response with the chunks preview, and `POST /ask/resume` resumes from the saved checkpoint with the human's decision. `generate_answer` requests a structured tool call; successful tool output contains machine-readable citations. A defensive fallback can return text with no citations.

## Routes

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Liveness check, no dependencies |
| GET | `/status` | Ingest state (`idle`/`running`/`ready`/`error`), chunk counts per publication, and whether answering is `live`, `not_configured`, `database_down`, `not_ready`, `no_credits`, `capped` or `key_rejected`. The last three are observations recorded by a failed call, not probes, and they expire so a topped-up account is noticed. |
| POST | `/ask` | Runs the graph; returns a complete answer or pauses at `human_review` with a chunks preview |
| POST | `/ask/resume` | Resumes a paused thread from its `MemorySaver` checkpoint with the human's approve/reject decision. A second decision while one is being carried out gets a 409, and repeating one that finished returns the same result without a new call |

## Eval Harness

Ragas evaluation over 50 questions spanning all 14 ingested IRS publications, scoring faithfulness, answer relevancy, and context precision. Questions include numeric exact-match cases (dollar thresholds, age limits, percentages) and conceptual retrieval cases. Claude judges and Voyage embeds, so the eval needs no third provider; the judge's embedder is `voyage-3` while the agent retrieves with `voyage-3.5-lite`, same vendor and same 1024 dimensions but not the same model. Every question's own scores are kept in the report alongside the aggregate, which is what turns a retrieval change into a paired comparison rather than two means that might differ by noise.

The run committed at `eval/report.json`, from 2026-11-22 at revision `9c1e98c`, scored by `claude-sonnet-4-6` with every one of the 50 questions scored on all three metrics. It carries `provenance`, `score_coverage` and `judge_cost`, so a later run can be compared against it on cost as well as on quality. The judge made 655 calls for $5.22, a median of $0.0061 each.

| Metric | Score |
|---|---|
| Faithfulness | 0.959 |
| Answer relevancy | 0.646 |
| Context precision | 0.865 |

Five [weekly runs](https://github.com/coreystevensdev/taxcite/actions/workflows/weekly-eval.yml) since then, from November 23 to December 21, 2026, scored 0.925 to 0.954 on faithfulness, 0.633 to 0.649 on answer relevancy and 0.844 to 0.860 on context precision. The committed run is the highest of the six on faithfulness and context precision.

The report uses the 2024 corpus, with 50/50 scores for each metric. The harness approves the retrieved passages itself, so a reviewer rejecting a bad set is not part of these scores. These measures do not establish current tax-law accuracy or independent citation verification. Before pinning, `ingest` pulled whatever revision the IRS was currently serving: 7 of the 50 questions asked for 2024 figures the 2025 revisions do not contain, the agent correctly declined to state them, and Ragas scored those refusals as total misses. That alone was worth 0.759 against 0.857 on context precision and 0.911 against 0.945 on faithfulness, both measured on the September run that was the committed baseline at the time.

Retrieval pulls up to 24 candidates and a Voyage `rerank-2` cross-encoder selects at most eight when more than eight are available. Vector search scores the query and the chunk in the same space independently, so it measures what a passage is about rather than whether it answers this question; a cross-encoder reads the pair together. Measured against the same corpus without it, context precision went 0.704 to 0.759, faithfulness 0.891 to 0.911, and answer relevancy down 0.023. Two reranked runs are committed to size the noise under those gaps, [`eval/runs/main-lines.json`](eval/runs/main-lines.json) and [`eval/runs/branch-sentences.json`](eval/runs/branch-sentences.json), with all 50 per-question scores in each, so the spread this paragraph rests on is a file you can open rather than a number to take on trust. What those two differ by is worth stating, because it decides whether their spread can stand in for noise at all. Both run the reranker over the same corpus and differ only in how an oversized block is subdivided: on PDF line breaks in `main-lines`, on sentence boundaries in `branch-sentences`. The sentence version did what it set out to do at the chunk level, cutting passages that start mid-word from 53% to 8% and ones ending with no terminal punctuation from 82% to 19%, and it bought nothing downstream. Context precision splits 19 better, 19 worse, 12 unchanged across the fifty questions, and faithfulness 13 against 15. A coin flip on both. The question it was written for, the Lifetime Learning Credit one, went 0.3333 to 0 on context precision, and it reads 0.3333 and 0 on two line-packed runs two days apart, so it swings without any help. Sentence chunking is therefore not in the pipeline, and these two files are what rejected it. The two retained runs are an illustrative sensitivity comparison, not repeated identical-condition trials. Each metric gets its own spread, because they are not alike: 0.0015 on context precision, 0.0014 on answer relevancy, and 0.0122 on faithfulness, which is eight times noisier than the other two. Relative to that illustrative spread, the context-precision gain was about 37x, faithfulness 1.6x and the answer-relevancy decline about 16x. These comparisons suggest a trade-off between precision and relevancy in the recorded runs; they are not statistical significance tests or generalized effect sizes.

Those numbers are worth reading alongside what they were a day earlier: **0.464 / 0.136 / 0.102**. The harness had never completed a run, so nothing had ever measured the retrieval path, and three bugs were sitting in it. PDF text came out of `pdfplumber` with the two columns zippered together, so every chunk was two half-sentences from unrelated passages. The IVFFlat index was created during migration, before any rows existed, and IVFFlat derives its centroids from the data present at build time, so on an empty table a query probed one meaningless list out of a hundred: 11 of the 50 questions retrieved nothing at all. Generation then ran at `max_tokens=1024`, which was survivable only while retrieval was returning nothing.

These defects were identified through an end-to-end evaluation rather than isolated component tests.

Run after ingestion:

```bash
python -m taxcite eval --dataset eval/dataset.jsonl --out eval/report.json
cat eval/report.json
```

## Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Retrieval | pgvector (HNSW, cosine) | Native PostgreSQL extension; no separate vector DB service. HNSW rather than IVFFlat because the index is built at migration time, before any rows exist |
| Embeddings | Voyage AI voyage-3.5-lite, 1024-dim | 1024-dimensional retrieval embeddings; no comparative benchmark is established by this repository |
| Agent | LangGraph StateGraph | Explicit state machine separates retrieval and generation; conditional routing is auditable |
| Generation | Anthropic claude-sonnet-4-6 | Forced tool call enforces structured citation output |
| Evaluation | Ragas faithfulness + answer_relevancy + context_precision | Standard RAG eval metrics; reproducible with `python -m taxcite eval` |
| Observability, LLM | LangSmith traces via `@traceable` + LangGraph auto-instrumentation | Token costs, latency, state transitions, and raw Anthropic messages in one trace tree. The only place a per-node failure is visible |
| Observability, HTTP | OpenTelemetry OTLP + `FastAPIInstrumentor`, Jaeger in compose | One span per request, which LangSmith does not give. Complementary rather than redundant, and off unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set, which only resolves inside the compose stack |
| API | FastAPI + uvicorn | Typed request/response schemas; easy local testing with TestClient |
| PDF parsing | pdfplumber | Page-accurate text extraction with page-number tracking for citations |
| Chunking | Custom overlap chunker | 1600-char target, one-paragraph overlap, page range tracking per chunk |

## Getting Started

```bash
docker compose up -d db        # start pgvector
cp .env.example .env           # fill in API keys
pip install -e ".[eval]"
python -m taxcite ingest       # fetch + parse + chunk + embed all 14 pubs (~5-10 min)
python -m taxcite serve        # start API at http://localhost:8000
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Can I deduct mortgage interest on my primary home?"}'
```

Or with Docker Compose:

```bash
cp .env.example .env
docker compose up -d
```

Compose needs no ingest step. When `VOYAGE_API_KEY` is set, `server.py` starts by
loading, in a background thread, every publication that is not in the database for
the current tax year. That is all 14 on a fresh `compose up` with a filled-in
`.env`, and the remainder after an ingest that was cut short. `/health` answers 200
straight away, and `/status` says `not_ready` until all 14 are in, roughly 5 to 10
minutes. One that fails is left for the next start and does not hold up the others.

The `publications` table records the tax year and chunk count each one was loaded
with. A publication added to `CORPUS` later loads the same way, and answers stay on
while it does. Running `taxcite ingest` again downloads all 14 but embeds only those
whose text changed.

## HITL Interrupt/Resume

The API supports human-in-the-loop review before the generation call. When enabled (always on by default), `POST /ask` may return an intermediate response:

```json
{
  "status": "awaiting_review",
  "thread_id": "uuid",
  "chunks_preview": [
    {"pub_id": "p936", "pages": "pp.12-14", "text": "Mortgage interest on your main home..."}
  ]
}
```

Call `POST /ask/resume` to continue:

```bash
curl -X POST http://localhost:8000/ask/resume \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "<uuid>", "approved": true}'
```

The graph resumes from the `MemorySaver` checkpoint and completes generation. Pass `"approved": false` to cancel without a Claude call. If generation fails, the same `thread_id` can be approved again or declined. An answer cut off at the length limit ends the run instead, because it was paid for and a second try would likely be cut off too.

## LangSmith Tracing

Every `graph.invoke()` call is traced to LangSmith when the following env vars are set:

```bash
export LANGCHAIN_API_KEY=lsv2_pt_...   # from smith.langchain.com
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_PROJECT=taxcite
```

The trace tree per request:

```
LangGraph run
  ├─ retrieve              (node span, auto-instrumented by LangGraph)
  │    └─ embed_query      (embedding span: Voyage AI latency + model)
  ├─ human_review          (node span: shows interrupt payload)
  └─ generate_answer       (llm span: Anthropic messages, token counts, cost)
```

Traces show: LangGraph state transitions (retrieve -> human_review -> generate_answer), the HITL interrupt point and resume event, the raw Anthropic messages payload, token counts and cost per node, Voyage AI embedding latency, and end-to-end latency across both the initial invoke and the resume call.

## How this was built

AI assistance was used. An early evaluation of this pipeline scored 0.464 faithfulness, 0.136 answer relevancy and 0.102 context precision before three retrieval and generation defects were addressed.

`pdfplumber` returned the two columns of each IRS page zippered together, so every chunk was two half-sentences from unrelated passages. The IVFFlat index was built during migration before any rows existed, and IVFFlat derives its centroids from the data present at build time, so on an empty table a query probed one meaningless list out of a hundred: 11 of the 50 questions retrieved nothing at all. Generation then ran at `max_tokens=1024`, which was survivable only because retrieval was returning nothing to write about.

None of that was visible from reading the code, and none of it would have been caught by a test that mocked the database or the PDF reader. It took running the eval end to end against real publications. End-to-end evaluation complements mocked unit tests by exercising the actual retrieval and generation pipeline.

Two guards exist because of it. The judge is wired explicitly in `_judge_llm` rather than left to whatever Ragas reaches for, so scoring cannot silently fall back to a provider this project does not configure. And every question's own score is committed next to the aggregate in `eval/report.json`, which is what makes a retrieval change a paired comparison rather than two means that might differ by noise. Both runs behind the reranker comparison are committed too, so the run-to-run spread the argument rests on is a file rather than a claim.

Answer relevancy at 0.646 is the weakest of the three scores, and it stays in Known Limitations.

## Failure Modes

[docs/failure-modes.md](docs/failure-modes.md) covers how each dependency fails, which tracer can actually see it, and what to do. It is written against the current node names and schema rather than from memory.

## Known Limitations

- Context window: retrieves top-8 chunks per question; multi-part questions spanning many publications may miss relevant context.
- No OCR: `pdfplumber` extracts digital text only; scanned pages (some older IRS pubs) are silently skipped. A publication with no readable text at all is logged and counts as loaded, with no chunks.
- Per-instance state: both the rate limiter and the HITL `MemorySaver` checkpointer are in-process. Interrupted threads are lost on restart and not shared across replicas; replace `MemorySaver` with `PostgresSaver` for production durability. The guard that stops two approvals of one question from both paying is in-process as well, and would have to move with it.
- **The corpus is pinned to one tax year, and the dataset has to move with it.** `TAX_YEAR` in `manifest.py` selects which revision `ingest` fetches, from `pub/irs-prior` where publications are addressed by year, rather than `pub/irs-pdf` which always serves the current one. Changing it means rewriting the dataset's dollar figures to match; leaving them out of step scores correct refusals as failures, which is what happened before pinning. The report records `corpus_tax_year` and flags any question whose ground truth names a different one, so the two drifting apart is visible rather than looking like poor retrieval.
- Answer relevancy at 0.646 is the weakest of the three metrics. Ragas scores it by generating questions from the answer and comparing them to the original. No answer scored above 0.748, and length doesn't explain it: in the committed report the longer half of the answers averaged 0.665 and the shorter half 0.626.
- Column detection is a heuristic: it looks for a density trough in word coverage across the page. It falls back to single-column when it finds none, which is right for covers and full-width tables, but an unusual layout could still be split in the wrong place.
- Publications are static snapshots. Re-ingesting fetches the same tax year again, so a newer edition needs `TAXCITE_TAX_YEAR` changed first. The next start then loads that year over the old one, and live answers stay off until every publication is in. If the IRS has not published one for that year, they stay off.
- LangSmith tracing is opt-in, and it is the only path here that reaches a real advisory class. `LANGCHAIN_TRACING_V2` defaults to `false` in `docker-compose.yml`, so the deployed demo does not trace. With it `true`, the `@traceable` decorators in `embed.py`, `rerank.py` and `agent.py` send runs to LangSmith, and older SDK versions let streaming token events bypass output redaction. `pyproject.toml` pins `langsmith>=0.8.18` for that reason, so the path is patched rather than open. It is recorded here because it was the one advisory of thirteen that this project could actually reach: the rest name APIs it never calls (`load_prompt`, `ChatOpenAI`, `pull_prompt`, `TracingMiddleware`, `langgraph_sdk`, and an `HTMLHeaderTextSplitter` in a project that chunks its own PDFs), which is why a version-based scan overstated the exposure.

## License

[MIT](LICENSE)
