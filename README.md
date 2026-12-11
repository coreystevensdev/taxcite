# TaxCite

![CI](https://github.com/coreystevensdev/taxcite/actions/workflows/tests.yml/badge.svg)
![223 tests](https://img.shields.io/badge/tests-223-brightgreen)

TaxCite is a retrieval-augmented generation application for US tax research. It indexes 14 IRS publications in PostgreSQL with pgvector, reranks 24 retrieved passages to eight and requests human approval before generating an answer with publication and page citations.

[Live demo](https://taxcite.coreystevens.dev/)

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

The LangGraph state machine has five nodes with two conditional edges. `retrieve` routes to `human_review` when chunks are found, or `no_documents` when the corpus has nothing. `human_review` calls `interrupt()` to pause the graph for human approval of the retrieved excerpts; the graph saves its checkpoint to `MemorySaver`, the server returns an intermediate response with the chunks preview, and `POST /ask/resume` resumes from the saved checkpoint with the human's decision. `generate_answer` forces a structured tool call so citations are always machine-readable rather than extracted from prose.

## Routes

| Method | Path | What it does |
|---|---|---|
| GET | `/health` | Liveness check, no dependencies |
| GET | `/status` | Ingest state (`idle`/`running`/`ready`/`error`), chunk counts per publication, and whether answering is `live`, `not_configured`, `no_credits` or `capped`. The last two are observations recorded by a failed generation, not probes, and they expire so a topped-up account is noticed. |
| POST | `/ask` | Runs the graph; returns a complete answer or pauses at `human_review` with a chunks preview |
| POST | `/ask/resume` | Resumes a paused thread from its `MemorySaver` checkpoint with the human's approve/reject decision |

## Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Retrieval | pgvector (HNSW, cosine) | Native PostgreSQL extension; no separate vector DB service. HNSW rather than IVFFlat because the index is built at migration time, before any rows exist |
| Embeddings | Voyage AI voyage-3.5-lite, 1024-dim | Outperforms OpenAI text-embedding-3-small on retrieval benchmarks at lower cost |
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

Compose needs no ingest step. `server.py` starts one in a background thread on
first boot when the corpus is empty and `VOYAGE_API_KEY` is set, which is the
state a fresh `compose up` with a filled-in `.env` produces. `/health` answers
200 straight away and queries return nothing until it finishes, roughly 5 to 10
minutes. Running `taxcite ingest` as well embeds all 14 publications a second
time, under a separate cost cap, for rows that upsert over the first set.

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

The reported November 22, 2026 Ragas run scored all 50 questions: faithfulness 0.959, context precision 0.865 and answer relevancy 0.646. See [per-question results](eval/report.json). The corpus is pinned to the dataset tax year. These scores measure the recorded evaluation, not tax advice accuracy.

The repository reports 223 tests. AI-assisted development was used; evaluation and tests helped identify retrieval and parsing defects.

## Known limitations

Retrieval is limited to eight chunks, scanned pages are not OCR-processed, and pending approvals and rate limits are process-local. Publications require re-ingestion when revised. Answer relevancy is the lowest reported metric. See [failure modes](docs/failure-modes.md) for dependency behavior.

## Further documentation

[Detailed engineering reference](README-engineering-reference.md)
