# TaxCite failure modes

How each dependency fails, what you can actually see when it does, and what to do.
Identifiers here are checked against the code; where a detection channel does not
exist, this says so rather than inventing one.

The graph has five nodes: `retrieve`, `human_review`, `generate_answer`,
`no_documents`, `rejected` (`agent.py:200-204`). There is no separate embedding or
chunk-search node; `retrieve` does both.

## What you can see, before any of the specific modes

`GET /health` returns `{"status": "ok"}` unconditionally and touches nothing. It
tells you the process is up and nothing else, so it stays 200 through every
failure below.

`GET /status` is the useful one, and it carries three signals:

- `ingest` is `idle | running | ready | error`. `ready` means every publication is
  loaded. The `error` field reflects the last ingest only, never the database, and
  `stage` then names the publications that failed.
- `chunks_by_pub` comes from a real query when `DATABASE_URL` is set. An empty map
  means the corpus was never ingested, or that the database did not answer. The
  second is logged as `Database unavailable for /status` and turns `answering` to
  `database_down`, unless a key is missing too.
- `answering` is `live` or the first of these that applies: `not_configured`,
  `database_down`, `no_credits`, `capped`, `key_rejected`, `not_ready`. Names only,
  never values. Check this before blaming the model for a 500. `not_configured` means
  a vendor key or `DATABASE_URL` is unset. `database_down` and `not_ready` come from
  the same query as `chunks_by_pub`, so they are current on every read. The other
  three are observed rather than probed, since checking costs a call, so each
  reports what the last call actually got back, clears on the next one that works,
  and expires after ten minutes. That distinction exists because on 2026-11-22 the
  balance hit zero, every answer failed, and this field said `live` throughout: key
  presence cannot tell configured from funded.

There are two tracers and they answer different questions. Reaching for the wrong
one is how you conclude a node failed when you cannot see nodes at all.

**LangSmith gives per-node spans.** LangGraph auto-instruments itself from
`LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY` and `LANGCHAIN_PROJECT` with no code
required, and three decorators add named spans on top: `@traceable` on
`generate_answer` (`agent.py`), `embed_query` (`embed.py`) and `rerank`
(`rerank.py`). This is the only place you can see `retrieve` succeed and
`generate_answer` fail. README "LangSmith Tracing" has the setup and the shape of
the trace tree.

**OpenTelemetry gives one span per HTTP request and nothing finer.**
`_configure_telemetry` wires an OTLP exporter only when `OTEL_EXPORTER_OTLP_ENDPOINT`
is set, and the only instrumentation is `FastAPIInstrumentor.instrument_app(app)`.
No per-node spans come out of it, so a Jaeger trace cannot tell you which node
failed. `docker-compose.yml` runs the `jaeger` service it points at, which
means those spans exist in the compose stack and not in the deployed container.

**Both default to off.** `LANGCHAIN_TRACING_V2` defaults to `false` in compose and
is set to `false` explicitly in CI, and the OTLP endpoint defaults to a hostname
that only resolves inside compose. Turn one on before you need it, not after.

So unless tracing was enabled ahead of time, the log line is the detection
channel. Server-side handlers log with the `thread_id` before converting to an
HTTP status.

## 1. Claude is slow, rate limited, or over budget

`generate_answer` calls `client.messages.create` with **no timeout set**
(`agent.py:123`). A slow API call blocks the request for as long as the SDK's own
default allows. This is worth knowing before you go looking for a 90 second
ceiling that does not exist.

Five distinct outcomes, and they are not interchangeable:

- The cost cap trips first. `CostBudgetExceeded` is caught and logged as
  `Cost cap tripped for thread <id>`, and the caller gets **503** with
  "Service temporarily unavailable due to usage limits." Budget figures stay in
  the log and out of the response on purpose.
- The account is out of credits. Logged as `Anthropic refused on balance for
  thread <id>`, and the caller gets **503** saying the deployment is out of model
  credits. This used to be a bare 500 from FastAPI's default handler, because
  `anthropic.BadRequestError` descends from `Exception` rather than `ValueError`
  or `RuntimeError` and no clause caught it. A `billing_error` type or the balance
  sentence in the message counts as this case; any other `BadRequestError` still
  reaches the default handler rather than being mislabelled.
- The key is turned down. Logged as `Anthropic rejected the key for thread <id>`,
  the caller gets **503**, and `answering` goes to `key_rejected`.
- Anything else the SDK raises, such as a rate limit or a dropped connection, is
  logged as `Anthropic failed for thread <id>` with a traceback, and the caller
  gets **503** with "Answer generation unavailable. Retry shortly." `answering`
  is left alone, because one failed call says nothing about the next.
- The answer runs past `max_tokens`. Logged as `Answer cut off for thread <id>`, and
  the caller gets **200** with a sentence saying so in place of the answer. The call
  was paid for, so the run ends there: approving again returns the same sentence
  instead of paying for another try.

Nothing in `src/` retries. The Anthropic SDK retries twice on its own before any
of this happens; Voyage's client does not retry.

**Recovery:** send the same `thread_id` to `POST /ask/resume` again. Approving
writes the answer from the passages already found, and declining ends the run
without another call. If the answer was written and the connection dropped before it
arrived, approving again returns it at no cost. For a tripped cost cap, the window has to pass or the budget
has to be raised; retrying immediately gets the same 503.

## 2. Postgres is unreachable

`retrieve` embeds the question and searches the `chunks` table, whose index is
**HNSW** (`db.py:47`, `ON chunks USING hnsw (embedding vector_cosine_ops)`). An
earlier version used IVFFlat and that was a defect, not a design: the index is
created at migration time before any rows exist, and IVFFlat derives its centroids
from the data present at build time, so it was trained on an empty table. HNSW
builds incrementally and does not care. Do not reintroduce IVFFlat here.

**Detection:** `psycopg2.OperationalError` is caught specifically and logged as
`Database unavailable for thread <id>`; the caller gets **503** with "Database
unavailable. Retry shortly." `/health` is still 200. `/status` says
`database_down`; its `error` field stays silent because that field is about ingest.

**Recovery:** bring the database back. The index is part of the table and comes
back with it, so there is nothing to rebuild by hand. If the data itself is
suspect, re-ingest (section 3); `upsert_chunk` is an upsert, so re-ingesting over
existing rows is safe.

After a restart of Postgres, the first question can still get that 503: the pool
hands out the connection the restart killed, then drops it. The next one connects.

## 3. Voyage turns a call down, during ingest or a query

Both paths call the same API. `embed_texts` during ingest, `embed_query` at
request time, both `voyage-3.5-lite` (`EMBED_MODEL`). The Ragas judge embeds with
`voyage-3`, which is a different model and only used by the eval.

**Detection, ingest:** `ingest` goes to `error` and the log has
`auto-ingest: failed at stage <pub>` with the cause. A failed download, a damaged PDF
or a refused batch costs that publication only, and the rest still load. A rejected
key, a tripped cost cap or a lost database ends the run, since the next publication
would fail the same way. A bug kills the thread instead of being logged as a failure,
but `ingest` still goes to `error`. Until every publication of the first load is in,
`answering` says `not_ready`. One added to `CORPUS` after that does not turn answers off.

**Detection, query:** a rejected key is logged as `Voyage rejected the key for
thread <id>` and turns `answering` to `key_rejected`. Anything else, such as a
rate limit, is logged as `Voyage failed for thread <id>` and leaves `answering`
alone. The caller gets **503** both ways.

**Recovery, rejected key:** replace `VOYAGE_API_KEY` and restart.

**Recovery, ingest:** restart. The server loads the publications whose row in
`publications` is missing or disagrees with the current tax year or the number of
chunks stored, and leaves the others alone. That works because each publication commits as a unit
and rolls back on a `psycopg2.Error`, so a mid-run failure leaves whole
publications, not half of one.

To redo one that is already loaded, run `python -m taxcite ingest p501`; without an
id it redoes all 14. It is safe to repeat: text that has not changed keeps its vectors
and costs nothing, and for the rest `db.py:142` is `ON CONFLICT (pub_id, ordinal) DO
UPDATE SET` while `prune_chunks` drops any trailing chunks a shorter re-parse leaves
behind. To pay for new vectors anyway, empty the `chunks` table and restart. After
a repair by hand `answering` goes back to `live` on its own, while `ingest` says
`error` until the next restart.

**Recovery, query:** retry after the per-minute window. Do not switch embedding
models to get around it. Stored vectors are 1024-dimensional and a different model
either mismatches the column or silently changes what "similar" means.

## 4. A human review that can never be resumed

`server.py` sets `_checkpointer = MemorySaver()` at module scope. Interrupt and
resume therefore work **within one process and only while it lives**.

Two ways this bites:

- The process restarts while a thread sits at `human_review`. The checkpoint is
  gone, and resuming that `thread_id` cannot find the state. A deploy does this to
  every pending review.
- More than one replica. A resume routed to a different process than the one
  holding the checkpoint fails the same way, non-deterministically.

**Detection:** a resume for a `thread_id` that the checkpointer does not have.
This looks like a client error and is not one.

**Recovery:** start over with a new `POST /ask`. The real fix is a
`PostgresSaver` on the same database, which `build_graph` and the comment above
`_checkpointer` both name; it is not wired up, so do not describe the deployment
as durable. `_deciding`, which stops two approvals of one question from both paying,
is in process memory too and would have to move with it.

## 5. Retrieval finds nothing

Not a failure. `_route_after_retrieve` sends an empty result to the
`no_documents` node, which answers that no relevant excerpts were found. The
pipeline refusing to answer is the designed behavior and the reason faithfulness
scores as high as it does.

It becomes a failure when it is *wrong*, and the known cause is a corpus and
dataset that disagree about the tax year. `manifest.TAX_YEAR` pins the corpus and
each eval ground truth states its own year; move one without the other and the
agent correctly refuses to state a year it does not have, which the eval scores as
zero. `corpus_tax_year` and `_pinned_year` in `eval_harness.py` exist to separate
that from a real failure.

## 6. Quality regresses without a test failing

A retrieval or prompt change can degrade answers while every test passes.

**Detection:** `python -m taxcite eval`, then compare against the scores in the
README. Read the per-question scores, not only the means: the report keeps every
question's own scores, which is what makes a retrieval change a paired comparison
instead of two means that might differ by noise.

**Before comparing anything, check provenance.** A run records `provenance`,
`score_coverage` and `judge_cost`, and `eval/report.json` carries all three: the
committed run is from 2026-11-22 at revision `9c1e98c`, scored by
`claude-sonnet-4-6`, with all 50 questions scored on all three metrics and 655
judge calls for $5.22. So it is a usable baseline on cost as well as quality,
which the 2026-09-11 run it eventually replaced was not, having predated every
one of those fields. Check the revision before attributing a difference to your
change rather than assuming the committed run is current.

**Publishable and promotable are different bars.** `MIN_SCORE_COVERAGE` is 0.9,
so a run publishes with 45 of 50 scored, while `tests/test_eval_page.py` holds
the committed report to every question scored, because a null renders as "n/a"
and shrinks what the page claims to have measured. A run can clear the first and
fail the second, and two did on 2026-11-22: the 04:49 run scored faithfulness
45 of 50 and the 22:36 run 49 of 50, both publishable and neither promotable.

The second of those is worth knowing about, because `check_coverage` calls a
thin run transient in its own message and that is not always what it is. One
question was lost to the judge writing `isn\'t` inside a JSON string, a legal
escape in Python and JavaScript and not in JSON. `temperature` is 0, so ragas'
three parse retries each received the identical invalid string. Repairing that
escape before the parse is what made a 50 of 50 run reachable; retrying harder
would not have.

**Recovery:** roll the change back and re-run. If a change is worth keeping at a
lower score, update the README's numbers and say why in the same commit.
