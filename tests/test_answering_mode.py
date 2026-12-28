"""Whether the page can offer a live answer, and what it falls back to.

The ask box has to work before the keys land or the product half of the demo
is a dead control. It answers from the 50 recorded eval runs in that case, and
the mode has to reach the page, because a recorded answer presented as a live
one is a claim the deployment has not earned.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

REPORT = Path(__file__).resolve().parent.parent / "eval" / "report.json"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)
    from taxcite.server import app

    return TestClient(app)


@pytest.fixture
def configured(client, monkeypatch):
    """Both keys, and a database with every publication loaded. Returns the chunk counts."""
    from taxcite import db
    from taxcite.manifest import CORPUS, TAX_YEAR

    counts = {pub.pub_id: 120 for pub in CORPUS}
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("VOYAGE_API_KEY", "pa-test")
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@localhost/nothing")
    monkeypatch.setattr(db, "get_connection", lambda: object())
    monkeypatch.setattr(db, "release_connection", lambda c: None)
    monkeypatch.setattr(db, "count_chunks", lambda c: counts)
    monkeypatch.setattr(
        db, "load_records", lambda c: {pub.pub_id: (TAX_YEAR, 120) for pub in CORPUS}
    )
    return counts


def test_status_says_answering_is_not_configured(client):
    body = client.get("/status").json()

    assert body["answering"] == "not_configured"


def test_status_says_live_once_everything_is_set(client, configured):
    assert client.get("/status").json()["answering"] == "live"


@pytest.mark.parametrize("setting", ["ANTHROPIC_API_KEY", "VOYAGE_API_KEY", "DATABASE_URL"])
def test_one_missing_setting_is_not_live(client, configured, monkeypatch, setting):
    """All three are needed to answer, so two are the same as none."""
    monkeypatch.delenv(setting)

    assert client.get("/status").json()["answering"] == "not_configured"


def test_status_is_not_live_until_every_publication_is_loaded(client, configured):
    del configured["p17"]
    assert client.get("/status").json()["answering"] == "not_ready"

    configured["p17"] = 120
    assert client.get("/status").json()["answering"] == "live"


def test_status_says_no_credits_once_a_generation_was_refused_on_balance(
    client, configured, monkeypatch
):
    """Key presence cannot tell a configured deployment from a funded one.

    On 2026-11-22 the balance hit zero, every answer 500'd, and this endpoint
    reported "live" the whole time, because all it checked was that the keys
    were set. It reports what the last generation actually got back now.
    """
    from taxcite import server

    monkeypatch.setitem(server._billing, "blocked", True)

    assert client.get("/status").json()["answering"] == "no_credits"


def test_no_credits_outranks_nothing_when_the_keys_are_gone(client, monkeypatch):
    """An unconfigured deployment is unconfigured whatever the last call did."""
    from taxcite import server

    monkeypatch.setitem(server._billing, "blocked", True)

    assert client.get("/status").json()["answering"] == "not_configured"


def test_the_recorded_answers_carry_citations(client):
    """What the fallback serves. An answer without the publication it came from
    is not what this product claims to do."""
    report = json.loads(REPORT.read_text())

    assert len(report["per_question"]) == 50
    for q in report["per_question"]:
        assert q["user_input"].strip()
        assert q["response"].strip()
        assert q["retrieved_contexts"], "a recorded answer with no passages cites nothing"


def test_status_does_not_leak_the_keys(client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret-value")
    monkeypatch.setenv("VOYAGE_API_KEY", "pa-secret-value")

    body = client.get("/status").text

    assert "secret-value" not in body


def test_status_survives_a_database_with_no_schema_yet(client, monkeypatch):
    """Before the first ingest the chunks table does not exist. /status is the
    endpoint you check to find that out, so it cannot be the one that crashes:
    it reported UndefinedTable as a 500 against a fresh database."""
    import psycopg2

    from taxcite import db

    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@localhost/nothing")
    monkeypatch.setattr(db, "get_connection", lambda: object())
    monkeypatch.setattr(db, "release_connection", lambda c: None)

    def no_table(_conn):
        raise psycopg2.errors.UndefinedTable('relation "chunks" does not exist')

    monkeypatch.setattr(db, "count_chunks", no_table)

    resp = client.get("/status")

    assert resp.status_code == 200
    body = resp.json()
    assert body["chunks_by_pub"] == {}
    assert body["answering"] == "not_configured"


def test_status_says_the_database_is_down_instead_of_failing(client, monkeypatch):
    """Port 1 refuses the connection, which is what a stopped Postgres does."""
    from taxcite import db

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setenv("VOYAGE_API_KEY", "pa-test")
    monkeypatch.setenv("DATABASE_URL", "postgresql://nobody@127.0.0.1:1/nothing")
    monkeypatch.setattr(db, "_pool", None)

    resp = client.get("/status")

    assert resp.status_code == 200
    assert resp.json()["answering"] == "database_down"
