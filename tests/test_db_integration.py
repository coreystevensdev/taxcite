"""Real-Postgres integration tests for the db layer.

Skipped when DATABASE_URL is not set. CI sets it, to a pgvector service container,
so these run on every push. To run them against a local Postgres with pgvector:

    DATABASE_URL=postgresql://user:pass@localhost/taxcite pytest tests/test_db_integration.py
"""
from __future__ import annotations

import os
import uuid

import pytest

from taxcite.chunk import Chunk

pytestmark = pytest.mark.skipif(
    not os.getenv("DATABASE_URL"),
    reason="DATABASE_URL not set; requires a live Postgres instance with pgvector",
)

_DIM = 1024


@pytest.fixture
def live_conn():
    from taxcite.db import close_pool, get_connection, release_connection, run_migration
    conn = get_connection()
    run_migration(conn)
    yield conn
    release_connection(conn)
    # Tears the pool down (not just this connection) so later test modules in
    # the same pytest process don't inherit a live pool when they mock get_connection.
    close_pool()


@pytest.fixture
def new_database(live_conn):
    """A schema with nothing in it, as the first migration of a new install finds it."""
    schema = f"inttest_{uuid.uuid4().hex[:8]}"
    with live_conn.cursor() as cur:
        cur.execute(f"CREATE SCHEMA {schema}; SET search_path TO {schema}, public")
    live_conn.commit()
    yield live_conn
    live_conn.rollback()
    with live_conn.cursor() as cur:
        cur.execute(f"DROP SCHEMA {schema} CASCADE")
    live_conn.commit()


def _pub() -> str:
    return f"inttest-{uuid.uuid4().hex[:8]}"


def test_upsert_and_search_round_trip(live_conn):
    from taxcite.db import search_chunks, upsert_chunk

    pub_id = _pub()
    chunk = Chunk(pub_id=pub_id, ordinal=0, first_page=1, last_page=1, text="Standard deduction amount.")
    embedding = [0.1] * _DIM

    upsert_chunk(live_conn, chunk, embedding)
    results = search_chunks(live_conn, embedding, top_k=5)

    assert any(r.pub_id == pub_id for r in results)


def test_upsert_is_idempotent(live_conn):
    from taxcite.db import count_chunks, upsert_chunk

    pub_id = _pub()
    chunk = Chunk(pub_id=pub_id, ordinal=0, first_page=1, last_page=1, text="original")
    embedding = [0.2] * _DIM

    upsert_chunk(live_conn, chunk, embedding)
    upsert_chunk(live_conn, chunk, embedding)

    counts = count_chunks(live_conn)
    assert counts.get(pub_id, 0) == 1


def test_prune_removes_stale_ordinals(live_conn):
    from taxcite.db import count_chunks, prune_chunks, upsert_chunk

    pub_id = _pub()
    embedding = [0.3] * _DIM

    for i in range(3):
        upsert_chunk(
            live_conn,
            Chunk(pub_id=pub_id, ordinal=i, first_page=i + 1, last_page=i + 1, text=f"chunk {i}"),
            embedding,
        )

    deleted = prune_chunks(live_conn, pub_id, keep_count=1)

    assert deleted == 2
    assert count_chunks(live_conn).get(pub_id, 0) == 1


def test_a_first_migration_waits_for_every_publication(new_database):
    from taxcite.db import load_records, run_migration
    from taxcite.manifest import CORPUS

    run_migration(new_database)

    assert load_records(new_database) == {pub.pub_id: (None, 0) for pub in CORPUS}


def test_an_older_database_keeps_the_chunks_it_paid_for(new_database):
    from taxcite.db import count_chunks, load_records, run_migration, upsert_chunk
    from taxcite.manifest import CORPUS, TAX_YEAR
    from taxcite.server import _missing_publications

    run_migration(new_database)
    for pub in CORPUS:
        for i in range(2):
            chunk = Chunk(pub_id=pub.pub_id, ordinal=i, first_page=1, last_page=1, text=f"t{i}")
            upsert_chunk(new_database, chunk, [0.1] * _DIM)
    with new_database.cursor() as cur:
        cur.execute("DROP TABLE publications")

    run_migration(new_database)

    records = load_records(new_database)
    assert records == {pub.pub_id: (TAX_YEAR, 2) for pub in CORPUS}
    assert _missing_publications(count_chunks(new_database), records) == []


def test_a_publication_added_later_is_not_marked_as_part_of_the_first_load(new_database):
    from taxcite.db import load_records, run_migration

    run_migration(new_database)
    with new_database.cursor() as cur:
        cur.execute("DELETE FROM publications WHERE pub_id = 'p17'")

    run_migration(new_database)

    assert "p17" not in load_records(new_database)


def test_loading_a_publication_again_embeds_only_what_changed(new_database, monkeypatch):
    from taxcite import ingest
    from taxcite.db import load_records, run_migration, stored_chunks
    from taxcite.manifest import CORPUS, TAX_YEAR

    pub = CORPUS[0]
    embedded = []
    text = ["first", "second"]
    monkeypatch.setattr(ingest, "fetch_publication", lambda pub: "ignored-path")
    monkeypatch.setattr(ingest, "parse_pdf", lambda path: [])
    monkeypatch.setattr(
        ingest,
        "chunk_pages",
        lambda pub_id, pages: [
            Chunk(pub_id=pub_id, ordinal=i, first_page=1, last_page=1, text=t)
            for i, t in enumerate(text)
        ],
    )
    monkeypatch.setattr(
        ingest, "embed_texts", lambda texts: embedded.append(texts) or [[0.1] * _DIM for _ in texts]
    )
    run_migration(new_database)

    ingest.load_publication(new_database, pub)
    ingest.load_publication(new_database, pub)
    assert embedded == [["first", "second"]]

    text.pop()
    ingest.load_publication(new_database, pub)
    assert embedded[1:] == [["first"]]
    assert [c.text for c in stored_chunks(new_database, pub.pub_id)] == ["first"]
    assert load_records(new_database)[pub.pub_id] == (TAX_YEAR, 1)


def test_a_postgres_restart_does_not_use_up_the_pool(live_conn):
    import psycopg2

    from taxcite.db import get_connection, release_connection

    for _ in range(12):
        conn = get_connection()
        pid = conn.info.backend_pid
        release_connection(conn)
        with live_conn.cursor() as cur:
            cur.execute("SELECT pg_terminate_backend(%s, 5000)", (pid,))
        live_conn.commit()
        with pytest.raises(psycopg2.OperationalError):
            get_connection()

    release_connection(get_connection())
