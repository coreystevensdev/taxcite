"""FastAPI server exposing the TaxCite agent over HTTP."""
from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import anthropic
import psycopg2
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field, field_validator
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from voyageai.error import AuthenticationError as VoyageKeyRejected
from voyageai.error import VoyageError

from taxcite import manifest
from taxcite.agent import AgentState, build_graph
from taxcite.cost import AnswerTruncated, CostBudgetExceeded
from taxcite.manifest import CORPUS, Publication

logger = logging.getLogger(__name__)

# Tracks background ingest state so /status can surface it.
_ingest: dict[str, object] = {"state": "idle"}

# Set when Anthropic refuses on balance, cleared by the next generation that
# works, which only /ask/resume runs. /status needs it because key presence cannot tell a configured
# deployment from a funded one, and on 2026-11-22 that gap let the endpoint
# report "live" through an outage where every answer 500'd.
#
# A dict for the same reason _ingest is one: the routes mutate it, and a plain
# module-level bool would need `global` in each of them to not quietly become a
# local that nothing reads.
_billing: dict[str, object] = {"blocked": False, "at": None}

# Set when a cost cap refuses a call, cleared by the next generation that
# completes. Five caps share this one boolean, so whichever tripped, only a
# finished generation shows all of them had budget.
# Separate from _billing because the two are different outages with the same
# 503: a funded account whose cap has tripped is not an unfunded one, and the
# remedies are opposite. /status reported "live" through eight cap trips on
# 2026-11-25 because `answering` had no state for this, which is the exact
# failure the comment above it warns about one outage earlier.
_capped: dict[str, object] = {"tripped": False, "at": None}

# Set when a vendor turns down its key. One flag each, because /ask only proves
# the Voyage key works and /ask/resume only the Anthropic one.
_voyage_key: dict[str, object] = {"rejected": False, "at": None}
_anthropic_key: dict[str, object] = {"rejected": False, "at": None}

# Both flags are observations, not probes: asking Anthropic for a balance, or a
# cap for its remaining budget, costs a call. So a failure records the time and
# /status believes it for this long, which is a circuit breaker's half-open
# state. The expiry is not a nicety. The page only offers a live ask while
# /status says live, so a latched flag means nothing reaches /ask/resume and
# nothing is left that could observe a top-up having fixed it.
_DEGRADED_TTL_SECONDS = 600


def _mark(flag: dict[str, object], key: str) -> None:
    flag[key] = True
    flag["at"] = time.monotonic()


def _clear(flag: dict[str, object], key: str) -> None:
    flag[key] = False
    flag["at"] = None


def _degraded(flag: dict[str, object], key: str) -> bool:
    """True while the recorded failure is still believed.

    An `at` of None means believe it until something clears it, which is what a
    caller setting the boolean on its own is asking for.
    """
    if not flag[key]:
        return False
    at = flag["at"]
    return at is None or (time.monotonic() - float(at)) < _DEGRADED_TTL_SECONDS

# An exhausted balance is a BadRequestError, so the caller's except clause has
# already settled the status by the time this runs.
#
# Two signals, because neither is enough alone. `type` is the structured one and
# the SDK prefers it: APIStatusError reads it off body["error"]["type"], and
# "billing_error" is in the ErrorType union. But no error_code exists for an
# empty balance (the documented ones are organisation and contract scoped, like
# enforced_spend_limit_reached), so `type` is as structured as this case gets,
# and whether Anthropic sends billing_error rather than invalid_request_error
# for a drained balance is not verifiable here without draining one. The text
# match stays as the path known to work, and a miss still falls through to the
# behaviour this had before rather than to a wrong answer.
_CREDIT_EXHAUSTED = "credit balance is too low"
_BILLING = "billing_error"


def _is_credit_exhausted(exc: anthropic.BadRequestError) -> bool:
    return getattr(exc, "type", None) == _BILLING or _CREDIT_EXHAUSTED in str(exc)


def _missing_publications(
    chunk_counts: dict[str, int], records: dict[str, tuple[str | None, int]]
) -> list[Publication]:
    # The count is compared too, so emptying the chunks table still means loading it again.
    return [
        pub
        for pub in CORPUS
        if records.get(pub.pub_id) != (manifest.TAX_YEAR, chunk_counts.get(pub.pub_id, 0))
    ]


# These would fail the next publication as well, some of them after paying for it.
_STOPS_INGEST = (
    VoyageKeyRejected,
    CostBudgetExceeded,
    psycopg2.OperationalError,
    psycopg2.InterfaceError,
)


def _run_ingest_thread(pubs: list[Publication]) -> None:
    """Load these publications into the vector store. Runs once in a daemon thread."""
    from taxcite import db
    from taxcite.ingest import load_publication

    _ingest["state"] = "running"
    _ingest.pop("error", None)
    logger.info("auto-ingest: starting")
    failed: dict[str, str] = {}
    conn = None
    try:
        conn = db.get_connection()
        for pub in pubs:
            _ingest["stage"] = pub.pub_id
            try:
                _, chunks = load_publication(conn, pub)
            except _STOPS_INGEST:
                raise
            except (RuntimeError, OSError, psycopg2.Error, VoyageError) as exc:
                # Covers FetchError/ParseError/EmbeddingError (RuntimeError
                # subclasses), file I/O (OSError), a row Postgres refuses, and
                # Voyage's own errors, which descend from Exception.
                failed[pub.pub_id] = f"{type(exc).__name__}: {exc}"
                logger.exception("auto-ingest: failed at stage %s", pub.pub_id)
                continue
            if not chunks:
                logger.warning("auto-ingest: %s has no readable text", pub.pub_id)
            logger.info("auto-ingest: %s done (%d chunks)", pub.pub_id, len(chunks))
        if failed:
            _ingest["state"] = "error"
            _ingest["stage"] = ", ".join(failed)
            _ingest["error"] = "; ".join(failed.values())
        else:
            _ingest["state"] = "ready"
            _ingest.pop("stage", None)
            logger.info("auto-ingest: complete")
    except _STOPS_INGEST as exc:
        _ingest["state"] = "error"
        # Surface the cause at the thread boundary so /status can report which stage failed.
        _ingest["error"] = f"{type(exc).__name__}: {exc}"
        logger.exception("auto-ingest: failed at stage %s", _ingest.get("stage"))
    finally:
        if _ingest["state"] == "running":
            _ingest["state"] = "error"  # a bug is taking the thread down
        if conn is not None:
            db.release_connection(conn)


def _configure_telemetry(app: FastAPI) -> None:
    """Wire OpenTelemetry OTLP tracing when OTEL_EXPORTER_OTLP_ENDPOINT is set.

    Traces are sent to a local Jaeger all-in-one instance by default.
    Set OTEL_EXPORTER_OTLP_ENDPOINT to override (e.g. a hosted collector).
    When the env var is absent, OTEL is a no-op and startup is unaffected.
    """
    endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not endpoint:
        return

    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    resource = Resource.create({"service.name": os.getenv("OTEL_SERVICE_NAME", "taxcite")})
    provider = TracerProvider(resource=resource)
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("DATABASE_URL"):
        from taxcite import db

        # Schema migration is idempotent; safe on every cold start.
        conn = db.get_connection()
        try:
            db.run_migration(conn)
            missing = _missing_publications(db.count_chunks(conn), db.load_records(conn))
        finally:
            db.release_connection(conn)

        # Load what is missing in the background: the whole corpus on first boot, the
        # rest of it after an ingest that died partway, or whatever a new tax year or a
        # longer CORPUS asks for. /health has to answer in the meantime, because the
        # deploy gives up on it after two minutes.
        if missing and os.getenv("VOYAGE_API_KEY"):
            t = threading.Thread(target=_run_ingest_thread, args=(missing,), daemon=True)
            t.start()
        else:
            _ingest["state"] = "idle" if missing else "ready"
    yield
    if os.getenv("DATABASE_URL"):
        from taxcite import db

        db.close_pool()


limiter = Limiter(key_func=get_remote_address)

app = FastAPI(title="TaxCite", version="0.1.0", lifespan=lifespan)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
_configure_telemetry(app)

# MemorySaver enables HITL interrupt/resume across requests (per-process).
# In a multi-replica deployment replace with PostgresSaver backed by the same DB.
_checkpointer = MemorySaver()
_graph = build_graph(checkpointer=_checkpointer)

# Runs with a decision under way. The checkpointer would let two approvals load
# the same paused run and pay for an answer each. Per process, like the runs.
_deciding: set[str] = set()
_deciding_lock = threading.Lock()


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class Citation(BaseModel):
    pub_id: str
    first_page: int
    last_page: int


class ChunkPreview(BaseModel):
    pub_id: str
    pages: str
    text: str


class AskCompleteResponse(BaseModel):
    status: Literal["complete"] = "complete"
    answer: str
    citations: list[Citation]


class AskAwaitingResponse(BaseModel):
    status: Literal["awaiting_review"] = "awaiting_review"
    thread_id: str
    chunks_preview: list[ChunkPreview]


class ResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=36, max_length=36)
    approved: bool

    @field_validator("thread_id")
    @classmethod
    def _must_be_uuid(cls, v: str) -> str:
        # thread_ids are server-minted UUIDs; reject anything else before it
        # reaches the checkpointer instead of probing arbitrary state keys.
        uuid.UUID(v)
        return v


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/status")
def status() -> dict:
    """Ingest state: idle | running | ready | error. Ready means every publication is loaded."""
    counts: dict = {}
    records: dict = {}
    database_down = False
    if os.getenv("DATABASE_URL"):
        from taxcite import db
        conn = None
        try:
            conn = db.get_connection()
            counts = db.count_chunks(conn)
            records = db.load_records(conn)
        except psycopg2.errors.UndefinedTable:
            # Before the first ingest the chunks table does not exist. This is
            # the endpoint you check to find that out, so it reports an empty
            # corpus rather than being the thing that fails.
            logger.info("chunk counts unavailable; corpus not ingested yet")
        except psycopg2.Error as exc:
            database_down = True
            logger.warning("Database unavailable for /status: %s", exc)
        finally:
            if conn is not None:
                db.release_connection(conn)

    # The page needs to know this before it renders a control that may not work.
    # Names only, never values: this endpoint is public.
    if not all(os.environ.get(k) for k in _REQUIRED_SETTINGS):
        answering = "not_configured"
    elif database_down:
        answering = "database_down"
    elif _degraded(_billing, "blocked"):
        # Observed, not probed: checking a balance costs a call, so this reports
        # what the last generation actually got back.
        answering = "no_credits"
    elif _degraded(_capped, "tripped"):
        # After no_credits on purpose. Both can be set at once, and an exhausted
        # balance outranks a tripped cap: it blocks every call rather than one
        # workload, and topping up is a different remedy from widening a cap.
        # Reporting the cap while the account is empty would send a reader to
        # fix the wrong thing.
        answering = "capped"
    elif _degraded(_voyage_key, "rejected") or _degraded(_anthropic_key, "rejected"):
        answering = "key_rejected"
    elif not records or any(p.pub_id in records for p in _missing_publications(counts, records)):
        # Last, because chunks_by_pub shows it too and the others appear nowhere else.
        # A missing publication with no record was added to a corpus that already
        # answered without it.
        answering = "not_ready"
    else:
        answering = "live"

    body: dict = {
        "ingest": _ingest["state"],
        "chunks_by_pub": counts,
        "answering": answering,
    }
    if "stage" in _ingest:
        body["stage"] = _ingest["stage"]
    if "error" in _ingest:
        # The raw cause (exception type + message, possibly a DSN or path) is in
        # the server log; the public endpoint gets a coarse flag only.
        body["error"] = "ingest failed; see server logs"
    return body


# All three are read deep inside graph nodes, where a missing one surfaces as a
# KeyError and reaches the caller as a 500 with a stack trace. Checked up front
# instead, so a deployment without them says so rather than looking broken.
_REQUIRED_SETTINGS = ("VOYAGE_API_KEY", "ANTHROPIC_API_KEY", "DATABASE_URL")

_KEY_REJECTED = "Question answering is unavailable: a service it needs turned down this deployment's key."


_TOO_LONG = (
    "The answer ran past the length limit and was cut off, so it is not shown. "
    "Try a narrower question."
)


def _require_settings() -> None:
    missing = [k for k in _REQUIRED_SETTINGS if not os.environ.get(k)]
    if missing:
        raise HTTPException(
            status_code=503,
            detail=(
                "Question answering is not configured on this deployment: "
                + ", ".join(missing)
                + " is unset. The evaluation report at / needs none of them and is unaffected."
            ),
        )


@app.post("/ask")
@limiter.limit("10/minute")
def ask(request: Request, req: AskRequest) -> AskCompleteResponse | AskAwaitingResponse:
    _require_settings()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    initial: AgentState = {
        "question": req.question,
        "chunks": [],
        "answer": "",
        "citations": [],
    }
    try:
        _graph.invoke(initial, config=config)
    except CostBudgetExceeded as exc:
        # Log the spend detail; don't hand budget figures to an anonymous caller.
        _mark(_capped, "tripped")
        logger.warning("Cost cap tripped for thread %s: %s", thread_id, exc)
        raise HTTPException(
            status_code=503,
            detail="Service temporarily unavailable due to usage limits. Retry later.",
        ) from exc
    except anthropic.BadRequestError as exc:
        # Nothing caught this before: BadRequestError descends from Exception,
        # not ValueError or RuntimeError, so it reached FastAPI's default
        # handler and a visitor saw a bare "Internal Server Error".
        if not _is_credit_exhausted(exc):
            raise
        _mark(_billing, "blocked")
        logger.error("Anthropic refused on balance for thread %s", thread_id)
        raise HTTPException(
            status_code=503,
            detail="Answer generation is unavailable: this deployment is out of model credits.",
        ) from exc
    except VoyageKeyRejected as exc:
        _mark(_voyage_key, "rejected")
        logger.error("Voyage rejected the key for thread %s", thread_id)
        raise HTTPException(status_code=503, detail=_KEY_REJECTED) from exc
    except VoyageError as exc:
        logger.exception("Voyage failed for thread %s", thread_id)
        raise HTTPException(status_code=503, detail="Search unavailable. Retry shortly.") from exc
    except psycopg2.OperationalError as exc:
        # DB is unreachable or down: a dependency failure, not a server bug.
        logger.exception("Database unavailable for thread %s", thread_id)
        raise HTTPException(status_code=503, detail="Database unavailable. Retry shortly.") from exc
    except (ValueError, RuntimeError, psycopg2.Error) as exc:
        # Covers: malformed state, LangGraph compile errors, in-flight DB query errors.
        logger.exception("Graph execution failed for thread %s", thread_id)
        raise HTTPException(status_code=500, detail="Graph execution failed. Check server logs.") from exc

    _clear(_voyage_key, "rejected")

    # Deliberately clears neither _billing nor _capped. This path stops at the
    # human_review interrupt, so it never calls Anthropic and never spends
    # against generation_cap. It used to clear both, which meant an /ask after a
    # refusal put /status back to "live" while generation was still broken, and
    # the five caps are independent, so passing query_embed_cap says nothing
    # about the one that tripped. Only /ask/resume observes either, so only it
    # clears.
    snapshot = _graph.get_state(config)

    if snapshot.next:
        # Graph is paused at the human_review interrupt.
        chunks = snapshot.values.get("chunks", [])
        return AskAwaitingResponse(
            thread_id=thread_id,
            chunks_preview=[
                ChunkPreview(
                    pub_id=c.pub_id,
                    pages=f"pp.{c.first_page}-{c.last_page}" if c.first_page != c.last_page else f"p.{c.first_page}",
                    # Whole passage, not a slice. Chunks target 1,600 characters
                    # and the gate used to send 300, so approving was a decision
                    # about a fifth of the text the model would then receive.
                    text=c.text,
                )
                for c in chunks
            ],
        )

    return _finished(snapshot.values)


def _finished(values: dict) -> AskCompleteResponse:
    return AskCompleteResponse(
        answer=values.get("answer", ""),
        citations=[Citation(**c) for c in values.get("citations", [])],
    )


@app.post("/ask/resume")
@limiter.limit("20/minute")
def ask_resume(request: Request, req: ResumeRequest) -> AskCompleteResponse:
    """Resume a graph run paused at the human_review interrupt."""
    with _deciding_lock:
        if req.thread_id in _deciding:
            raise HTTPException(status_code=409, detail="This question is already being answered.")
        _deciding.add(req.thread_id)
    try:
        return _decide(req)
    finally:
        _deciding.discard(req.thread_id)


def _decide(req: ResumeRequest) -> AskCompleteResponse:
    config = {"configurable": {"thread_id": req.thread_id}}

    snapshot = _graph.get_state(config)
    if not snapshot or not snapshot.next:
        # The reply to an earlier decision may never have arrived, so the same one
        # again gets the result it already has.
        decided = snapshot.values.get("human_approved") if snapshot else None
        if decided is req.approved:
            return _finished(snapshot.values)
        if decided is True:
            raise HTTPException(
                status_code=409,
                detail="This question was already answered. Approve it again to see the answer.",
            )
        raise HTTPException(status_code=404, detail="No interrupted run found for this thread_id.")

    try:
        if "generate_answer" in snapshot.next:
            # An earlier approval failed, so the run is past its pause. LangGraph
            # ignores a resume value there and generates whatever was decided, so
            # this decision is recorded as the review's own.
            _graph.update_state(config, {"human_approved": req.approved}, as_node="human_review")
            _graph.invoke(None, config=config)
        else:
            _graph.invoke(Command(resume=req.approved), config=config)
    except AnswerTruncated as exc:
        # This try was paid for and another would likely overrun the same way, so the
        # run ends here and approving again costs nothing.
        logger.warning("Answer cut off for thread %s: %s", req.thread_id, exc)
        _graph.update_state(
            config, {"answer": _TOO_LONG, "citations": []}, as_node="generate_answer"
        )
    except CostBudgetExceeded as exc:
        _mark(_capped, "tripped")
        logger.warning("Cost cap tripped for thread %s: %s", req.thread_id, exc)
        raise HTTPException(
            status_code=503,
            detail="Service temporarily unavailable due to usage limits. Retry later.",
        ) from exc
    except anthropic.BadRequestError as exc:
        # Nothing caught this before: BadRequestError descends from Exception,
        # not ValueError or RuntimeError, so it reached FastAPI's default
        # handler and a visitor saw a bare "Internal Server Error".
        if not _is_credit_exhausted(exc):
            raise
        _mark(_billing, "blocked")
        logger.error("Anthropic refused on balance for thread %s", req.thread_id)
        raise HTTPException(
            status_code=503,
            detail="Answer generation is unavailable: this deployment is out of model credits.",
        ) from exc
    except anthropic.AuthenticationError as exc:
        _mark(_anthropic_key, "rejected")
        logger.error("Anthropic rejected the key for thread %s", req.thread_id)
        raise HTTPException(status_code=503, detail=_KEY_REJECTED) from exc
    except anthropic.APIError as exc:
        logger.exception("Anthropic failed for thread %s", req.thread_id)
        raise HTTPException(status_code=503, detail="Answer generation unavailable. Retry shortly.") from exc
    except psycopg2.OperationalError as exc:
        # DB is unreachable or down: a dependency failure, not a server bug.
        logger.exception("Database unavailable for thread %s", req.thread_id)
        raise HTTPException(status_code=503, detail="Database unavailable. Retry shortly.") from exc
    except (ValueError, RuntimeError, psycopg2.Error) as exc:
        # Covers: bad resume state, LangGraph internal errors, in-flight DB query errors.
        logger.exception("Graph resume failed for thread %s", req.thread_id)
        raise HTTPException(status_code=500, detail="Graph resume failed. Check server logs.") from exc

    if req.approved:
        # An answer was generated, so this is the only path that has seen a
        # funded account, a cap with budget left and an Anthropic key that works.
        _clear(_billing, "blocked")
        _clear(_capped, "tripped")
        _clear(_anthropic_key, "rejected")
    return _finished(_graph.get_state(config).values)


_WEB = Path(__file__).resolve().parent / "web"
_PAGE = _WEB / "index.html"


def _find_report() -> Path:
    """Locate eval/report.json whether running from the repo or the image.

    Installed, __file__ sits in site-packages and walking up from it lands
    nowhere near the report, which the Dockerfile copies next to the working
    directory. The repo layout made the local test pass and the container 404.
    """
    override = os.environ.get("TAXCITE_EVAL_REPORT")
    candidates = [Path(override)] if override else []
    candidates += [
        Path.cwd() / "eval" / "report.json",
        Path(__file__).resolve().parent.parent.parent / "eval" / "report.json",
    ]
    return next((c for c in candidates if c.is_file()), candidates[-1])

# The report is ~700KB of mostly prose, so it compresses to a fraction of that.
app.add_middleware(GZipMiddleware, minimum_size=1024)


# The page used to carry both of these inline, which is why it could not have a
# Content-Security-Policy worth setting: any policy permitting its own <script>
# also permits an injected one. Nine innerHTML assignments render report prose,
# so that was the surface worth closing.
#
# Served as files rather than nonced inline: a nonce has to change per response,
# the page is a FileResponse off disk, and templating it just to vary one
# attribute buys nothing that 'self' does not already give. Files also cache.
@app.get("/app.css", include_in_schema=False)
async def app_css():
    return FileResponse(_WEB / "app.css", media_type="text/css")


@app.get("/app.js", include_in_schema=False)
async def app_js():
    return FileResponse(_WEB / "app.js", media_type="application/javascript")


@app.get("/preview.png", include_in_schema=False)
async def link_preview():
    return FileResponse(_WEB / "preview.png", media_type="image/png")


# Built once. style-src keeps 'unsafe-inline' because five style= attributes and
# one element.style assignment remain in the markup, and style injection is a far
# smaller problem than script injection; script-src carries no such escape.
# Google Fonts needs the stylesheet host on style-src and the font host on
# font-src, which is the one pair that cannot be 'self'.
_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'none'; "
    "object-src 'none'"
)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("Content-Security-Policy", _CSP)
    return response


@app.get("/", include_in_schema=False)
async def eval_page():
    """The ask box, and below it the browsable eval report.

    The report half generates nothing: the page reads the committed file and
    renders it. The ask box falls back to that file too when /status is not live.
    """
    return FileResponse(_PAGE, media_type="text/html")


@app.get("/eval/report.json", include_in_schema=False)
async def eval_report():
    """Served from the file rather than rebuilt, so a reader can diff what the
    page shows against what the repository contains."""
    report = _find_report()
    if not report.is_file():
        raise HTTPException(status_code=404, detail="eval report not found")
    return FileResponse(report, media_type="application/json")
