# TaxCite

![CI](https://github.com/coreystevensdev/taxcite/actions/workflows/tests.yml/badge.svg)
![223 tests](https://img.shields.io/badge/tests-223-brightgreen)

TaxCite is a retrieval-augmented generation application for US tax research. It indexes 14 IRS publications (2024 by default) in PostgreSQL with pgvector, retrieves up to 24 passages, reranks to at most eight and requests human approval before generating an answer with model-produced publication and page citations.

[Live demo](https://taxcite.coreystevens.dev/)

The public demo presents a recorded 50-question evaluation with retrieved passages, answers and individual scores. It is a research demonstration, not a substitute for current tax guidance.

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

The graph pauses after retrieval using `interrupt()` and saves its state in `MemorySaver`. The client reviews the excerpts and submits a decision to `/ask/resume`. Approved requests generate an answer through a structured tool call with machine-readable citations. Citation structure does not independently verify the accuracy of a claim.

## Routes

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Liveness check, no dependencies |
| GET | `/status` | Ingest state (`idle`/`running`/`ready`/`error`), chunk counts per publication, and whether answering is `live`, `not_configured`, `no_credits` or `capped`. The last two are observations recorded by a failed generation, not probes, and they expire so a topped-up account is noticed. |
| POST | `/ask` | Runs the graph; returns a complete answer or pauses at `human_review` with a chunks preview |
| POST | `/ask/resume` | Resumes a paused thread from its `MemorySaver` checkpoint with the human's approve/reject decision |

## Tech Stack

| Layer | Technology |
| --- | --- |
| API | Python, FastAPI, uvicorn |
| Retrieval | PostgreSQL, pgvector HNSW, cosine similarity |
| Embeddings and reranking | Voyage AI voyage-3.5-lite, rerank-2 |
| Orchestration | LangGraph |
| Generation | Anthropic Claude |
| Evaluation | Ragas |
| Observability | LangSmith, OpenTelemetry, Jaeger |
| PDF processing | pdfplumber, custom overlapping chunks with page ranges |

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

Compose starts ingestion automatically when the corpus is empty and `VOYAGE_API_KEY` is configured. Wait for ingestion to finish before querying (approximately 5 to 10 minutes). Check `/status` for progress; a separate ingest command is unnecessary.

## HITL Interrupt/Resume

The API supports human-in-the-loop review before the generation call. When enabled (always on by default), `POST /ask` may return an intermediate response:

```json
{
  "status": "awaiting_review",
  "thread_id": "uuid",
  "chunks_preview": [
    {"pub_id": "p936", "pages": "pp.12-14", "excerpt": "Mortgage interest on your main home..."}
  ]
}
```

Call `POST /ask/resume` to continue:

```bash
curl -X POST http://localhost:8000/ask/resume \
  -H "Content-Type: application/json" \
  -d '{"thread_id": "<uuid>", "approved": true}'
```

The graph resumes from the `MemorySaver` checkpoint and completes generation. Pass `"approved": false` to cancel without a Claude call.

## Evaluation

The November 22, 2026 Ragas run reported scores for all 50 questions:

| Metric | Score |
| --- | ---: |
| Faithfulness | 0.959 |
| Context precision | 0.865 |
| Answer relevancy | 0.646 |

Reproduce with `python -m taxcite eval` using configured provider credentials. See [per-question results](eval/report.json). The recorded run uses the 2024 corpus, with all 50 questions scored on all three metrics. The same model (`claude-sonnet-4-6`) wrote the answers and graded them, so read the scores as self-graded. These are Ragas quality scores, not percentages of tax answers or citations independently verified as correct.

**223 tests (pytest)**, including PostgreSQL integration tests; CI enforces 100% combined statement and branch coverage. Coverage does not establish live-model accuracy. AI-assisted development was used; evaluation and tests helped identify retrieval and parsing defects.

## Known limitations

Retrieval is limited to at most eight chunks, scanned pages are not OCR-processed, and pending approvals and rate limits are process-local. Publications require re-ingestion when revised. Answer relevancy is the lowest reported metric. See [failure modes](docs/failure-modes.md) for dependency behavior.

## Further documentation

[Detailed engineering reference](README-engineering-reference.md)

## License

[MIT](LICENSE)
