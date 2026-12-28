"""Tests for the FastAPI server endpoints."""

from __future__ import annotations

import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import psycopg2
import anthropic
import httpx
import pytest
import voyageai.error
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from taxcite.chunk import Chunk
from taxcite.cost import AnswerTruncated, CostBudgetExceeded
from taxcite.fetch import FetchError
from taxcite.manifest import CORPUS, TAX_YEAR
from taxcite.parse import ParseError
from taxcite.server import app

_BASE_STATE = {
    "question": "q",
    "chunks": [],
    "answer": "",
    "citations": [],
}

_VALID_THREAD_ID = "123e4567-e89b-12d3-a456-426614174000"


def _bad_request(message: str) -> "anthropic.BadRequestError":
    response = httpx.Response(
        400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    )
    return anthropic.BadRequestError(message, response=response, body=None)


def _credit_error() -> "anthropic.BadRequestError":
    return _bad_request("Your credit balance is too low to access the Anthropic API.")


def _rejected_anthropic_key() -> "anthropic.AuthenticationError":
    response = httpx.Response(
        401, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    )
    return anthropic.AuthenticationError("invalid x-api-key", response=response, body=None)


def _mock_graph(
    answer: str = "",
    citations: list | None = None,
    interrupted: bool = False,
    chunks: list | None = None,
) -> MagicMock:
    """Build a mock _graph that mimics LangGraph's invoke/get_state API."""
    mg = MagicMock()
    mg.invoke.return_value = None  # return value unused; server reads via get_state

    snapshot = MagicMock()
    if interrupted:
        snapshot.next = ("human_review",)
        snapshot.values = {**_BASE_STATE, "chunks": chunks or []}
    else:
        snapshot.next = ()
        snapshot.values = {**_BASE_STATE, "answer": answer, "citations": citations or []}

    mg.get_state.return_value = snapshot
    return mg


class TestHealth:
    def test_returns_200(self):
        client = TestClient(app)
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok"}


@pytest.fixture(autouse=True)
def fresh_rate_limit():
    """Clear the limiter before each test, because /ask allows 10 a minute and
    this file makes more calls than that. The budget used to be shared across
    the whole file, so adding a test could push an unrelated one into a 429,
    which is how three of them failed in the full suite while passing alone.

    It has to be server.limiter rather than app.state.limiter: the @limiter.limit
    decorators bound to the module-level object at import time, so swapping what
    app.state points at resets nothing.
    """
    from taxcite import server

    server.limiter.reset()
    yield


@pytest.fixture(autouse=True)
def configured_deployment(monkeypatch):
    """These tests patch the graph, so the vendor keys never get used. /ask now
    refuses up front when they are unset, which is a precondition these tests
    always assumed and never stated. tests/test_ask_without_keys.py covers the
    unset case.

    CI points DATABASE_URL at an empty Postgres, where /status is never live, so
    the database here is a stand-in with every publication loaded."""
    monkeypatch.setenv("VOYAGE_API_KEY", "test-voyage-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@localhost/nothing")
    _stub_db(monkeypatch, chunk_counts={pub.pub_id: 120 for pub in CORPUS})


@pytest.fixture
def no_outages(monkeypatch):
    """The outage flags are module state, and other tests here leave them set."""
    from taxcite import server

    for flag in (server._billing, server._capped, server._voyage_key, server._anthropic_key):
        for key in flag:
            monkeypatch.setitem(flag, key, None)


class TestAsk:
    def test_returns_complete_answer_and_citations(self):
        citations = [{"pub_id": "p17", "first_page": 3, "last_page": 4}]
        mock = _mock_graph("Yes, it is deductible.", citations)
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post("/ask", json={"question": "Is mortgage interest deductible?"})

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "complete"
        assert body["answer"] == "Yes, it is deductible."
        assert body["citations"] == citations

    def test_returns_awaiting_review_when_graph_interrupted(self):
        from taxcite.chunk import Chunk

        fake_chunk = Chunk(
            pub_id="p936", ordinal=0, first_page=1, last_page=2, text="Mortgage interest rules."
        )
        mock = _mock_graph(interrupted=True, chunks=[fake_chunk])
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post("/ask", json={"question": "Can I deduct interest?"})

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "awaiting_review"
        assert "thread_id" in body
        assert len(body["chunks_preview"]) == 1
        assert body["chunks_preview"][0]["pub_id"] == "p936"

    def test_review_gate_sends_the_whole_passage(self):
        """Approving has to be a decision about the text the model will read.

        Chunks target 1,600 characters and the gate used to send text[:300],
        so a reviewer was approving roughly a fifth of each passage.
        """
        from taxcite.chunk import Chunk

        long_text = "Deductible mortgage interest. " * 90
        fake_chunk = Chunk(pub_id="p936", ordinal=0, first_page=4, last_page=4, text=long_text)
        mock = _mock_graph(interrupted=True, chunks=[fake_chunk])
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post("/ask", json={"question": "Can I deduct interest?"})

        preview = resp.json()["chunks_preview"][0]
        assert len(long_text) > 300
        assert preview["text"] == long_text
        assert preview["pages"] == "p.4"

    def test_empty_question_returns_422(self):
        client = TestClient(app)
        resp = client.post("/ask", json={"question": ""})
        assert resp.status_code == 422

    def test_missing_question_returns_422(self):
        client = TestClient(app)
        resp = client.post("/ask", json={})
        assert resp.status_code == 422

    def test_agent_exception_returns_500(self):
        mock = MagicMock()
        mock.invoke.side_effect = RuntimeError("db unreachable")
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post("/ask", json={"question": "test question"})

        assert resp.status_code == 500

    def test_cost_budget_exceeded_returns_503(self):
        from taxcite.cost import CostBudgetExceeded

        mock = MagicMock()
        mock.invoke.side_effect = CostBudgetExceeded("monthly-budget tripped")
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post("/ask", json={"question": "test question"})

        assert resp.status_code == 503

    def test_credit_exhaustion_returns_503_not_500(self):
        mock = MagicMock()
        mock.invoke.side_effect = _credit_error()
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post("/ask", json={"question": "test question"})

        assert resp.status_code == 503
        assert "model credits" in resp.json()["detail"]

    def test_a_different_bad_request_is_not_called_a_credit_problem(self):
        # BadRequestError covers every malformed request, so only a billing type or
        # the balance message counts. Anything else keeps the behaviour it had.
        mock = MagicMock()
        mock.invoke.side_effect = _bad_request("max_tokens: must be >= 1")
        with patch("taxcite.server._graph", mock):
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.post("/ask", json={"question": "test question"})

        assert resp.status_code == 500
        assert "model credits" not in resp.text

    def test_a_refusal_makes_status_say_no_credits(self):
        # The end-to-end shape of the 2026-11-22 outage: a refusal happens, and
        # the endpoint a reader checks has to stop saying live. Asserting only
        # the 503 leaves the recording untested, which a mutation proved.
        from taxcite import server

        server._billing["blocked"] = False
        mock = MagicMock()
        mock.invoke.side_effect = _credit_error()
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            assert client.post("/ask", json={"question": "test question"}).status_code == 503
            assert client.get("/status").json()["answering"] == "no_credits"

    def test_a_cap_trip_makes_status_say_capped(self):
        # The 2026-11-25 outage: the embed cap tripped eight times, every /ask
        # returned 503, and /status said "live" the whole way through because
        # `answering` had no state for a cap. Asserting only the 503 is what let
        # that ship, which is the same hole the credit test above closed.
        from taxcite import server
        from taxcite.cost import CostBudgetExceeded

        server._billing["blocked"] = False
        server._capped["tripped"] = False
        mock = MagicMock()
        mock.invoke.side_effect = CostBudgetExceeded("embedding blocked by cost cap")
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            assert client.post("/ask", json={"question": "test question"}).status_code == 503
            assert client.get("/status").json()["answering"] == "capped"

    def test_an_empty_balance_outranks_a_tripped_cap(self):
        # Both flags can be set at once. Topping up an account and widening a
        # cap are different remedies, and the empty balance blocks every call
        # rather than one workload, so it has to win or a reader fixes the
        # wrong thing.
        from taxcite import server

        server._billing["blocked"] = True
        server._capped["tripped"] = True
        client = TestClient(app)
        assert client.get("/status").json()["answering"] == "no_credits"

    def test_a_working_generation_clears_the_credit_flag(self):
        # Otherwise the first refusal latches and /status reports no_credits
        # forever, which is the same defect as reporting live forever. It has to
        # be the resume path: /ask stops at the interrupt and never generates.
        from taxcite import server

        server._billing["blocked"] = True
        server._billing["at"] = None
        # interrupted=True so get_state reports a run waiting at the gate,
        # which is what /ask/resume checks before it resumes anything.
        mock = _mock_graph(interrupted=True)
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post(
                "/ask/resume",
                json={"thread_id": "11111111-2222-3333-4444-555555555555", "approved": True},
            )
            assert resp.status_code == 200
            assert client.get("/status").json()["answering"] == "live"

    def test_an_ask_does_not_clear_a_refusal_it_never_saw(self):
        # /ask stops at the human_review interrupt, so it never calls Anthropic.
        # It used to clear the flag anyway, which put /status back to "live"
        # while generation was still refusing, and the page reads /status before
        # every question, so the next visitor was offered an answer that failed.
        from taxcite import server

        server._billing["blocked"] = True
        server._billing["at"] = None
        server._capped["tripped"] = False
        mock = _mock_graph("Yes, it is deductible.", [])
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            assert client.post("/ask", json={"question": "test question"}).status_code == 200
            assert client.get("/status").json()["answering"] == "no_credits"

    def test_an_ask_does_not_clear_a_cap_trip_it_never_spent_against(self):
        # Five caps, one boolean. Passing query_embed_cap says nothing about
        # generation_cap, which is the one a resume trips.
        from taxcite import server

        server._billing["blocked"] = False
        server._capped["tripped"] = True
        server._capped["at"] = None
        mock = _mock_graph("Yes, it is deductible.", [])
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            assert client.post("/ask", json={"question": "test question"}).status_code == 200
            assert client.get("/status").json()["answering"] == "capped"

    def test_a_stale_refusal_expires_so_the_page_can_try_again(self):
        # The page only offers a live ask while /status says live, so a latched
        # flag means nothing reaches /ask/resume and nothing can observe that a
        # top-up fixed it. The flag is an observation and it goes stale.
        import time

        from taxcite import server

        server._capped["tripped"] = False
        server._billing["blocked"] = True
        server._billing["at"] = time.monotonic() - (server._DEGRADED_TTL_SECONDS + 1)
        client = TestClient(app)
        assert client.get("/status").json()["answering"] == "live"

        server._billing["at"] = time.monotonic()
        assert client.get("/status").json()["answering"] == "no_credits"

    def test_database_unavailable_returns_503(self):
        import psycopg2

        mock = MagicMock()
        mock.invoke.side_effect = psycopg2.OperationalError("could not connect to server")
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post("/ask", json={"question": "test question"})

        assert resp.status_code == 503
        assert "Database unavailable" in resp.json()["detail"]

    def test_db_query_error_returns_500(self):
        import psycopg2

        mock = MagicMock()
        mock.invoke.side_effect = psycopg2.ProgrammingError("relation does not exist")
        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post("/ask", json={"question": "test question"})

        assert resp.status_code == 500


    def test_a_rejected_voyage_key_is_a_503_until_an_ask_gets_through(self, no_outages):
        # voyageai's errors descend from Exception, so none of the clauses for
        # RuntimeError saw this one: the caller got a bare 500 and /status went
        # on saying "live".
        rejected = MagicMock()
        rejected.invoke.side_effect = voyageai.error.AuthenticationError("Provided API key is invalid.")
        client = TestClient(app)
        with patch("taxcite.server._graph", rejected):
            resp = client.post("/ask", json={"question": "test question"})
            assert resp.status_code == 503
            assert "key" in resp.json()["detail"]
            assert client.get("/status").json()["answering"] == "key_rejected"

        with patch("taxcite.server._graph", _mock_graph(interrupted=True)):
            assert client.post("/ask", json={"question": "test question"}).status_code == 200
            assert client.get("/status").json()["answering"] == "live"

    def test_a_voyage_outage_is_a_503_that_leaves_status_alone(self, no_outages):
        # One rate-limited call says nothing about the next, so it must not turn
        # live answers off for everyone else.
        mock = MagicMock()
        mock.invoke.side_effect = voyageai.error.RateLimitError("slow down")
        client = TestClient(app)
        with patch("taxcite.server._graph", mock):
            resp = client.post("/ask", json={"question": "test question"})

        assert resp.status_code == 503
        assert "Retry" in resp.json()["detail"]
        assert client.get("/status").json()["answering"] == "live"


class TestIngestThread:
    def test_a_rejected_voyage_key_is_an_ingest_failure(self):
        from taxcite import server

        with (
            patch.dict(server._ingest, {}, clear=True),
            patch("taxcite.db.get_connection", return_value=MagicMock()),
            patch("taxcite.db.release_connection"),
            patch("taxcite.ingest.fetch_publication", return_value="ignored-path"),
            patch("taxcite.ingest.parse_pdf", return_value=[]),
            patch("taxcite.ingest.chunk_pages", return_value=[MagicMock(text="c0")]),
            patch(
                "taxcite.ingest.embed_texts",
                side_effect=voyageai.error.AuthenticationError("Provided API key is invalid."),
            ),
        ):
            server._run_ingest_thread(list(CORPUS))

            assert server._ingest["state"] == "error"
            assert "AuthenticationError" in server._ingest["error"]

    def test_records_failing_stage_and_cause(self):
        from taxcite import server

        # release_connection has to be patched alongside get_connection, the way
        # the three tests below already do it. _run_ingest_thread returns the
        # connection in a finally, and a real pool refuses a MagicMock with
        # "trying to put unkeyed connection". This passed only while nothing
        # earlier in the session had opened a pool.
        with (
            patch.dict(server._ingest, {}, clear=True),
            patch("taxcite.db.get_connection") as mock_conn,
            patch("taxcite.db.release_connection"),
            patch("taxcite.ingest.fetch_publication", side_effect=RuntimeError("HTTP 404 from IRS")),
        ):
            mock_conn.return_value = MagicMock()
            server._run_ingest_thread(list(CORPUS))

            assert server._ingest["state"] == "error"
            assert server._ingest["stage"]  # first pub in CORPUS
            assert "RuntimeError" in server._ingest["error"]
            assert "HTTP 404" in server._ingest["error"]

    def test_status_surfaces_error(self):
        from taxcite import server

        with (
            patch.dict(
                server._ingest,
                {"state": "error", "stage": "p17", "error": "RuntimeError: boom"},
                clear=True,
            ),
            patch("taxcite.server.os.getenv", return_value=None),
        ):
            client = TestClient(app)
            resp = client.get("/status")

            assert resp.status_code == 200
            body = resp.json()
            assert body["ingest"] == "error"
            assert body["stage"] == "p17"
            # The raw exception cause stays in the log, not the public response.
            assert body["error"] == "ingest failed; see server logs"
            assert "RuntimeError" not in body["error"]

    def test_commits_once_per_publication_not_per_chunk(self):
        from taxcite import server
        from taxcite.chunk import Chunk
        from taxcite.manifest import Publication

        pub = Publication("p501", "Test Pub")
        chunks = [
            Chunk(pub_id="p501", ordinal=i, first_page=i + 1, last_page=i + 1, text=f"c{i}")
            for i in range(3)
        ]
        conn = MagicMock()

        with (
            patch.dict(server._ingest, {}, clear=True),
            patch("taxcite.ingest.fetch_publication", return_value="ignored-path"),
            patch("taxcite.ingest.parse_pdf", return_value=[]),
            patch("taxcite.ingest.chunk_pages", return_value=chunks),
            patch("taxcite.ingest.embed_texts", return_value=[[0.0] * 1024] * len(chunks)),
            patch("taxcite.db.get_connection", return_value=conn),
            patch("taxcite.db.release_connection"),
            patch("taxcite.db.upsert_chunk") as mock_upsert,
            patch("taxcite.db.prune_chunks") as mock_prune,
        ):
            server._run_ingest_thread([pub])

            assert server._ingest["state"] == "ready"
            assert mock_upsert.call_count == len(chunks)
            for call in mock_upsert.call_args_list:
                assert call.kwargs["commit"] is False
            assert mock_prune.call_args.kwargs["commit"] is False
            conn.commit.assert_called_once()
            conn.rollback.assert_not_called()

    def test_rolls_back_publication_on_db_error(self):
        from taxcite import server
        from taxcite.chunk import Chunk
        from taxcite.manifest import Publication

        pub = Publication("p501", "Test Pub")
        chunks = [Chunk(pub_id="p501", ordinal=0, first_page=1, last_page=1, text="c0")]
        conn = MagicMock()

        with (
            patch.dict(server._ingest, {}, clear=True),
            patch("taxcite.ingest.fetch_publication", return_value="ignored-path"),
            patch("taxcite.ingest.parse_pdf", return_value=[]),
            patch("taxcite.ingest.chunk_pages", return_value=chunks),
            patch("taxcite.ingest.embed_texts", return_value=[[0.0] * 1024]),
            patch("taxcite.db.get_connection", return_value=conn),
            patch("taxcite.db.release_connection"),
            patch("taxcite.db.upsert_chunk"),
            patch(
                "taxcite.db.prune_chunks", side_effect=psycopg2.OperationalError("connection reset")
            ),
        ):
            server._run_ingest_thread([pub])

            assert server._ingest["state"] == "error"
            conn.rollback.assert_called_once()
            conn.commit.assert_not_called()

    def test_unexpected_bug_class_propagates_instead_of_being_absorbed(self):
        """A defect outside the narrowed except (e.g. an AttributeError from a
        real code bug) must crash instead of being silently reported as an
        ordinary ingest failure."""
        from taxcite import server

        with (
            patch.dict(server._ingest, {}, clear=True),
            patch("taxcite.db.get_connection", return_value=MagicMock()),
            patch("taxcite.db.release_connection"),
            patch("taxcite.ingest.fetch_publication", side_effect=AttributeError("real bug")),
        ):
            with pytest.raises(AttributeError):
                server._run_ingest_thread(list(CORPUS))

            assert server._ingest["state"] == "error"  # not "running" for good

    @pytest.mark.parametrize(
        "failure",
        [
            FetchError("timed out"),
            ParseError("damaged"),
            voyageai.error.InvalidRequestError("batch too large"),
            psycopg2.DataError("bad row"),
        ],
        ids=lambda exc: type(exc).__name__,
    )
    def test_one_bad_publication_does_not_hold_up_the_rest(self, failure):
        from taxcite import server

        first, bad, last = CORPUS[:3]
        loaded = []

        def load(conn, pub):
            if pub is bad:
                raise failure
            loaded.append(pub)
            return [], [MagicMock()]

        with (
            patch.dict(server._ingest, {}, clear=True),
            patch("taxcite.ingest.load_publication", load),
        ):
            server._run_ingest_thread([first, bad, last])

            assert loaded == [first, last]
            assert server._ingest["state"] == "error"
            assert server._ingest["stage"] == bad.pub_id
            assert str(failure) in server._ingest["error"]

    @pytest.mark.parametrize(
        "failure",
        [
            voyageai.error.AuthenticationError("bad key"),
            CostBudgetExceeded("monthly-budget tripped"),
            psycopg2.OperationalError("server closed the connection"),
            psycopg2.InterfaceError("connection already closed"),
        ],
        ids=lambda exc: type(exc).__name__,
    )
    def test_a_failure_every_publication_would_share_ends_the_load(self, failure):
        from taxcite import server

        with (
            patch.dict(server._ingest, {}, clear=True),
            patch("taxcite.ingest.load_publication", side_effect=failure) as load,
        ):
            server._run_ingest_thread(list(CORPUS))

            assert load.call_count == 1
            assert server._ingest["state"] == "error"
            assert server._ingest["stage"] == CORPUS[0].pub_id

    def test_a_publication_with_no_readable_text_is_still_a_finished_load(self, caplog):
        from taxcite import server

        with (
            patch.dict(server._ingest, {}, clear=True),
            patch("taxcite.ingest.load_publication", return_value=([], [])),
        ):
            server._run_ingest_thread([CORPUS[0]])

            assert server._ingest["state"] == "ready"
        assert f"{CORPUS[0].pub_id} has no readable text" in caplog.text

    def test_a_database_that_refuses_the_connection_is_an_ingest_failure(self):
        from taxcite import server

        with (
            patch.dict(server._ingest, {}, clear=True),
            patch(
                "taxcite.db.get_connection",
                side_effect=psycopg2.OperationalError("too many clients already"),
            ),
            patch("taxcite.db.release_connection") as release,
        ):
            server._run_ingest_thread(list(CORPUS))

            assert server._ingest["state"] == "error"
            assert "too many clients" in server._ingest["error"]
            release.assert_not_called()


class TestAskResume:
    def test_a_rejected_anthropic_key_is_a_503_until_a_generation_gets_through(self, no_outages):
        body = {"thread_id": _VALID_THREAD_ID, "approved": True}
        waiting = _mock_graph(interrupted=True)
        waiting.invoke.side_effect = _rejected_anthropic_key()
        client = TestClient(app)
        with patch("taxcite.server._graph", waiting):
            resp = client.post("/ask/resume", json=body)
            assert resp.status_code == 503
            assert "key" in resp.json()["detail"]
            assert client.get("/status").json()["answering"] == "key_rejected"

            # /ask only searches, so it cannot vouch for this key
            waiting.invoke.side_effect = None
            assert client.post("/ask", json={"question": "test question"}).status_code == 200
            assert client.get("/status").json()["answering"] == "key_rejected"

            assert client.post("/ask/resume", json=body).status_code == 200
            assert client.get("/status").json()["answering"] == "live"

    def test_an_anthropic_outage_is_a_503_that_leaves_status_alone(self, no_outages):
        waiting = _mock_graph(interrupted=True)
        waiting.invoke.side_effect = anthropic.APIConnectionError(
            request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        )
        client = TestClient(app)
        with patch("taxcite.server._graph", waiting):
            resp = client.post("/ask/resume", json={"thread_id": _VALID_THREAD_ID, "approved": True})

        assert resp.status_code == 503
        assert "Retry" in resp.json()["detail"]
        assert client.get("/status").json()["answering"] == "live"

    def test_declining_a_run_clears_nothing(self, no_outages):
        # Nothing was generated, so the refusal is still the latest word.
        from taxcite import server

        server._mark(server._billing, "blocked")
        client = TestClient(app)
        with patch("taxcite.server._graph", _mock_graph(interrupted=True)):
            body = {"thread_id": _VALID_THREAD_ID, "approved": False}
            assert client.post("/ask/resume", json=body).status_code == 200
            assert client.get("/status").json()["answering"] == "no_credits"

    def test_resume_returns_final_answer(self):
        mock = _mock_graph("Deductible under Pub 936.", [])
        # First get_state call: graph is interrupted; second: completed.
        completed_snapshot = MagicMock()
        completed_snapshot.next = ()
        completed_snapshot.values = {
            **_BASE_STATE,
            "answer": "Deductible under Pub 936.",
            "citations": [],
        }

        interrupted_snapshot = MagicMock()
        interrupted_snapshot.next = ("human_review",)
        interrupted_snapshot.values = _BASE_STATE

        mock.get_state.side_effect = [interrupted_snapshot, completed_snapshot]

        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post(
                "/ask/resume",
                json={"thread_id": _VALID_THREAD_ID, "approved": True},
            )

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "complete"
        assert body["answer"] == "Deductible under Pub 936."

    def test_resume_unknown_thread_id_returns_404(self):
        mock = MagicMock()
        not_found_snapshot = MagicMock()
        not_found_snapshot.next = ()  # no interrupted run
        mock.get_state.return_value = not_found_snapshot

        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post(
                "/ask/resume",
                json={"thread_id": "11111111-2222-3333-4444-555555555555", "approved": True},
            )

        assert resp.status_code == 404

    def test_resume_non_uuid_thread_id_returns_422(self):
        client = TestClient(app)
        resp = client.post("/ask/resume", json={"thread_id": "not-a-uuid", "approved": True})
        assert resp.status_code == 422

    def test_resume_cost_budget_exceeded_returns_503(self):
        from taxcite.cost import CostBudgetExceeded

        interrupted = MagicMock()
        interrupted.next = ("human_review",)
        interrupted.values = _BASE_STATE
        mock = MagicMock()
        mock.get_state.return_value = interrupted
        mock.invoke.side_effect = CostBudgetExceeded("monthly-budget tripped")

        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post(
                "/ask/resume", json={"thread_id": _VALID_THREAD_ID, "approved": True}
            )

        assert resp.status_code == 503
        assert "usage limits" in resp.json()["detail"]

    def test_resume_db_operational_error_returns_503(self):
        import psycopg2

        interrupted = MagicMock()
        interrupted.next = ("human_review",)
        interrupted.values = _BASE_STATE
        mock = MagicMock()
        mock.get_state.return_value = interrupted
        mock.invoke.side_effect = psycopg2.OperationalError("connection refused")

        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post(
                "/ask/resume", json={"thread_id": _VALID_THREAD_ID, "approved": True}
            )

        assert resp.status_code == 503
        assert "Database unavailable" in resp.json()["detail"]

    def test_resume_runtime_error_returns_500(self):
        interrupted = MagicMock()
        interrupted.next = ("human_review",)
        interrupted.values = _BASE_STATE
        mock = MagicMock()
        mock.get_state.return_value = interrupted
        mock.invoke.side_effect = RuntimeError("internal graph error")

        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post(
                "/ask/resume", json={"thread_id": _VALID_THREAD_ID, "approved": True}
            )

        assert resp.status_code == 500


_ANSWER = {"answer": "Yes, up to a limit.", "citations": []}


@pytest.fixture
def review(monkeypatch, no_outages):
    """A question waiting for its decision in the real graph. What a second
    decision does is up to LangGraph, so the mocks above cannot show it."""
    from taxcite import agent, server

    passage = Chunk(pub_id="p936", ordinal=0, first_page=2, last_page=2, text="Home interest.")
    generate = MagicMock(return_value=_ANSWER)
    monkeypatch.setattr(agent, "retrieve", lambda state: {"chunks": [passage]})
    monkeypatch.setattr(agent, "generate_answer", lambda state: generate())
    monkeypatch.setattr(server, "_graph", agent.build_graph(checkpointer=MemorySaver()))

    client = TestClient(app)
    thread_id = client.post("/ask", json={"question": "Is it deductible?"}).json()["thread_id"]

    def decide(approved):
        return client.post("/ask/resume", json={"thread_id": thread_id, "approved": approved})

    return SimpleNamespace(decide=decide, generate=generate)


class TestSecondDecision:
    def test_an_answer_lost_on_the_way_back_can_be_fetched_again_for_free(self, review):
        first = review.decide(True)

        again = review.decide(True)

        assert again.status_code == 200
        assert again.json() == first.json()
        assert review.generate.call_count == 1

    def test_a_cancellation_lost_on_the_way_back_can_be_repeated(self, review):
        first = review.decide(False)

        assert review.decide(False).json() == first.json()

    def test_declining_an_answered_question_says_the_answer_is_there(self, review):
        review.decide(True)

        resp = review.decide(False)

        assert resp.status_code == 409
        assert "already answered" in resp.json()["detail"]

    def test_approving_a_declined_question_does_not_reopen_it(self, review):
        review.decide(False)

        assert review.decide(True).status_code == 404
        assert review.generate.call_count == 0

    def test_an_answer_that_ran_too_long_is_paid_for_once(self, review):
        review.generate.side_effect = AnswerTruncated("model hit max_tokens")

        first = review.decide(True)

        assert first.status_code == 200
        assert "length limit" in first.json()["answer"]
        assert review.decide(True).json() == first.json()
        assert review.generate.call_count == 1

    def test_a_decline_after_a_failed_approval_writes_nothing(self, review):
        review.generate.side_effect = [RuntimeError("cut off"), _ANSWER]
        assert review.decide(True).status_code == 500

        resp = review.decide(False)

        assert resp.status_code == 200
        assert "not approved" in resp.json()["answer"]
        assert review.generate.call_count == 1

    def test_a_failed_approval_can_be_approved_again(self, review):
        review.generate.side_effect = [RuntimeError("cut off"), _ANSWER]
        assert review.decide(True).status_code == 500

        assert review.decide(True).json()["answer"] == _ANSWER["answer"]
        assert review.generate.call_count == 2

    def test_two_approvals_at_once_pay_for_one_answer(self, review):
        writing, finish = threading.Event(), threading.Event()

        def write():
            writing.set()
            finish.wait(timeout=5)
            return _ANSWER

        review.generate.side_effect = write
        with ThreadPoolExecutor() as pool:
            first = pool.submit(review.decide, True)
            assert writing.wait(timeout=5)
            second = review.decide(True)
            finish.set()

        assert second.status_code == 409
        assert first.result().json()["answer"] == _ANSWER["answer"]
        assert review.generate.call_count == 1


class TestRateLimit:
    def test_ask_returns_429_when_rate_limit_exhausted(self):
        from slowapi import Limiter
        from slowapi.util import get_remote_address

        original = app.state.limiter
        app.state.limiter = Limiter(key_func=get_remote_address)
        mock = _mock_graph("answer", [])
        try:
            with patch("taxcite.server._graph", mock):
                client = TestClient(app)
                for _ in range(10):  # exhaust the 10/minute limit
                    client.post("/ask", json={"question": "test"})
                resp = client.post("/ask", json={"question": "test"})
        finally:
            app.state.limiter = original

        assert resp.status_code == 429

    def test_resume_returns_429_when_rate_limit_exhausted(self):
        from slowapi import Limiter
        from slowapi.util import get_remote_address

        original = app.state.limiter
        app.state.limiter = Limiter(key_func=get_remote_address)
        not_found = MagicMock()
        not_found.next = ()
        mock = MagicMock()
        mock.get_state.return_value = not_found
        try:
            with patch("taxcite.server._graph", mock):
                client = TestClient(app)
                for _ in range(20):  # exhaust the 20/minute limit
                    client.post(
                        "/ask/resume", json={"thread_id": _VALID_THREAD_ID, "approved": True}
                    )
                resp = client.post(
                    "/ask/resume", json={"thread_id": _VALID_THREAD_ID, "approved": True}
                )
        finally:
            app.state.limiter = original

        assert resp.status_code == 429


def _typed_bad_request(error_type: str, message: str) -> "anthropic.BadRequestError":
    """A 400 carrying a body, which is where the SDK reads `type` from."""
    response = httpx.Response(
        400, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    )
    return anthropic.BadRequestError(
        message,
        response=response,
        body={"error": {"type": error_type, "message": message}},
    )


class TestCreditExhaustionDetection:
    """Two signals, and the structured one is the one the SDK asks for."""

    def test_the_sentence_is_still_recognised(self):
        from taxcite.server import _is_credit_exhausted

        assert _is_credit_exhausted(_credit_error())

    def test_a_typed_billing_error_is_recognised_without_the_sentence(self):
        # The SDK says of the message field: "its wording can change, so don't
        # match on it." This is the case a reworded message would produce.
        from taxcite.server import _is_credit_exhausted

        exc = _typed_bad_request("billing_error", "Your plan cannot complete this request.")

        assert _is_credit_exhausted(exc)

    def test_an_ordinary_typed_400_is_left_alone(self):
        from taxcite.server import _is_credit_exhausted

        exc = _typed_bad_request("invalid_request_error", "messages.0.content: too long")

        assert not _is_credit_exhausted(exc)

    def test_a_bad_request_with_no_body_falls_back_to_the_text(self):
        """body=None means type is None, which is the shape the live SDK gave
        before it populated type at all. The fallback has to survive that."""
        from taxcite.server import _is_credit_exhausted

        assert _is_credit_exhausted(_bad_request("Your credit balance is too low."))
        assert not _is_credit_exhausted(_bad_request("overloaded"))


def test_eval_report_404s_when_the_file_is_absent(monkeypatch, tmp_path):
    # TAXCITE_EVAL_REPORT is the first candidate, not a hard override: a path
    # that does not exist falls through to the repo copy, which does. So the
    # locator itself is what has to be pointed at nothing here. The route's job
    # is a 404 rather than a 500 off a FileResponse on a missing file.
    monkeypatch.setattr("taxcite.server._find_report", lambda: tmp_path / "nope.json")

    with TestClient(app) as client:
        resp = client.get("/eval/report.json")

    assert resp.status_code == 404
    assert resp.json()["detail"] == "eval report not found"


def test_configure_telemetry_wires_otel_when_an_endpoint_is_set(monkeypatch):
    from fastapi import FastAPI

    from taxcite.server import _configure_telemetry

    instrumented = []
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    monkeypatch.setattr(
        "opentelemetry.instrumentation.fastapi.FastAPIInstrumentor.instrument_app",
        classmethod(lambda cls, app, **kw: instrumented.append(app)),
    )

    fresh = FastAPI()
    _configure_telemetry(fresh)

    # Constructing the exporter must not reach the collector: a down Jaeger
    # cannot be allowed to block startup.
    assert instrumented == [fresh]


def test_configure_telemetry_is_a_no_op_without_an_endpoint(monkeypatch):
    from fastapi import FastAPI

    from taxcite.server import _configure_telemetry

    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    touched = []
    monkeypatch.setattr(
        "opentelemetry.instrumentation.fastapi.FastAPIInstrumentor.instrument_app",
        classmethod(lambda cls, app, **kw: touched.append(app)),
    )

    _configure_telemetry(FastAPI())

    assert touched == []


def _stub_db(monkeypatch, chunk_counts, records=None):
    """Stand in for every db call the lifespan makes, so nothing opens a socket.

    Unless a test says otherwise, the records are what a first load leaves behind."""
    if records is None:
        records = {
            pub.pub_id: (TAX_YEAR, chunk_counts[pub.pub_id]) if pub.pub_id in chunk_counts else (None, 0)
            for pub in CORPUS
        }
    calls = {"migrated": 0, "released": 0, "closed": 0}
    conn = MagicMock()

    monkeypatch.setattr("taxcite.db.get_connection", lambda: conn)
    monkeypatch.setattr(
        "taxcite.db.run_migration", lambda c: calls.__setitem__("migrated", calls["migrated"] + 1)
    )
    monkeypatch.setattr("taxcite.db.count_chunks", lambda c: chunk_counts)
    monkeypatch.setattr("taxcite.db.load_records", lambda c: records)
    monkeypatch.setattr(
        "taxcite.db.release_connection",
        lambda c: calls.__setitem__("released", calls["released"] + 1),
    )
    monkeypatch.setattr(
        "taxcite.db.close_pool", lambda: calls.__setitem__("closed", calls["closed"] + 1)
    )
    return calls


def test_cold_start_migrates_and_starts_ingest_on_an_empty_corpus(monkeypatch):
    import threading as _threading

    from taxcite import server as srv

    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@localhost/nothing")
    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")
    calls = _stub_db(monkeypatch, chunk_counts={})

    started = _threading.Event()
    monkeypatch.setattr(srv, "_run_ingest_thread", lambda pubs: started.set())

    with TestClient(app):
        pass

    # The whole point of backgrounding this: /health answers 200 immediately, so
    # the deploy's check does not time out while the corpus loads.
    assert started.wait(timeout=5.0), "ingest thread never ran"
    assert calls["migrated"] == 1
    assert calls["released"] == 1
    assert calls["closed"] == 1


def test_cold_start_with_a_populated_corpus_starts_no_ingest(monkeypatch):
    from taxcite import server as srv

    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@localhost/nothing")
    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")
    calls = _stub_db(monkeypatch, chunk_counts={pub.pub_id: 120 for pub in CORPUS})

    ran = []
    monkeypatch.setattr(srv, "_run_ingest_thread", ran.append)

    with TestClient(app):
        pass

    # Re-ingesting on every restart would spend the whole Voyage budget on a
    # corpus that is already there.
    assert ran == []
    assert srv._ingest["state"] == "ready"
    assert calls["migrated"] == 1
    assert calls["closed"] == 1


def test_a_restart_loads_only_what_an_unfinished_ingest_left_out(monkeypatch):
    from taxcite import server as srv

    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@localhost/nothing")
    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")
    _stub_db(monkeypatch, chunk_counts={pub.pub_id: 120 for pub in CORPUS[:-2]})

    started = queue.SimpleQueue()
    monkeypatch.setattr(srv, "_run_ingest_thread", started.put)

    with TestClient(app):
        assert started.get(timeout=5.0) == list(CORPUS[-2:])


def _records(**changes):
    """Every publication loaded with 120 chunks this year, except where told otherwise."""
    records = {pub.pub_id: (TAX_YEAR, 120) for pub in CORPUS}
    records.update(changes)
    return {pub_id: record for pub_id, record in records.items() if record}


@pytest.mark.parametrize(
    "counts,records,loads,answering",
    [
        pytest.param({}, {}, [], "live", id="unchanged"),
        pytest.param({}, {"p17": ("2019", 120)}, ["p17"], "not_ready", id="another tax year"),
        pytest.param({"p17": 0}, {}, ["p17"], "not_ready", id="chunks deleted by hand"),
        pytest.param({"p17": 0}, {"p17": (TAX_YEAR, 0)}, [], "live", id="no readable text"),
        pytest.param({"p17": 0}, {"p17": (None, 0)}, ["p17"], "not_ready", id="first load unfinished"),
        pytest.param({"p17": 0}, {"p17": None}, ["p17"], "live", id="added to the corpus since"),
    ],
)
def test_what_a_start_loads_and_whether_answers_wait_for_it(
    monkeypatch, no_outages, counts, records, loads, answering
):
    from taxcite import server as srv

    chunk_counts = {pub.pub_id: 120 for pub in CORPUS} | counts
    _stub_db(monkeypatch, {k: n for k, n in chunk_counts.items() if n}, _records(**records))
    started = queue.SimpleQueue()
    monkeypatch.setattr(srv, "_run_ingest_thread", started.put)

    with TestClient(app) as client:
        assert client.get("/status").json()["answering"] == answering
        if loads:
            assert [pub.pub_id for pub in started.get(timeout=5.0)] == loads
    assert started.empty()


def test_a_half_loaded_corpus_does_not_count_as_ready(monkeypatch):
    from taxcite import server as srv

    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@localhost/nothing")
    monkeypatch.delenv("VOYAGE_API_KEY")
    monkeypatch.setitem(srv._ingest, "state", "running")
    _stub_db(monkeypatch, chunk_counts={"p936": 120})

    with TestClient(app):
        assert srv._ingest["state"] == "idle"


class TestResumeDegradation:
    """/ask/resume carries its own copy of /ask's BadRequestError handler.

    Only the /ask copy had a test. Resume is where a visitor has already
    approved and is waiting for the answer, so this is the worse moment of the
    two to return a bare Internal Server Error.
    """

    def _interrupted_then(self, side_effect):
        mock = MagicMock()
        interrupted = MagicMock()
        interrupted.next = ("human_review",)
        interrupted.values = _BASE_STATE
        mock.get_state.return_value = interrupted
        mock.invoke.side_effect = side_effect
        return mock

    def test_credit_exhaustion_on_resume_returns_503(self):
        from taxcite import server

        server._billing.update({"blocked": False, "at": None})
        mock = self._interrupted_then(_credit_error())

        with patch("taxcite.server._graph", mock):
            client = TestClient(app)
            resp = client.post(
                "/ask/resume", json={"thread_id": _VALID_THREAD_ID, "approved": True}
            )

        assert resp.status_code == 503
        assert "model credits" in resp.json()["detail"]
        # /status reads this flag, so an exhaustion discovered on resume has to
        # set it too or the page keeps claiming the deployment is healthy.
        assert server._billing["blocked"] is True

    def test_a_different_bad_request_on_resume_is_not_called_a_credit_problem(self):
        from taxcite import server

        server._billing.update({"blocked": False, "at": None})
        mock = self._interrupted_then(_bad_request("max_tokens: must be >= 1"))

        with patch("taxcite.server._graph", mock):
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.post(
                "/ask/resume", json={"thread_id": _VALID_THREAD_ID, "approved": True}
            )

        # Re-raised rather than relabelled, so it keeps the 500 it always had.
        # Calling a malformed request a billing problem sends the operator to
        # top up an account that is fine.
        assert resp.status_code == 500
        assert "model credits" not in resp.text
        assert server._billing["blocked"] is False


def test_cold_start_without_a_database_url_touches_no_database(monkeypatch):
    """Explicitly unset, not merely absent.

    This arc used to be covered by accident: locally DATABASE_URL is unset so
    every TestClient start took it, while CI sets the var for its pgvector
    service and so never did. The suite read 100% here and 99.82% there, for
    the same code. Monkeypatching both directions is what makes the coverage
    independent of whichever environment happens to run it.
    """
    from taxcite import server as srv

    monkeypatch.delenv("DATABASE_URL", raising=False)
    touched = []
    monkeypatch.setattr("taxcite.db.get_connection", lambda: touched.append("open"))
    monkeypatch.setattr("taxcite.db.close_pool", lambda: touched.append("close"))

    with TestClient(app):
        pass

    # A deployment with no database still has to serve /health, which is what
    # lets a platform start the container before the database is attached.
    assert touched == []
    assert srv._ingest["state"] in {"idle", "ready", "running", "error"}
