from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import psycopg2
import pytest

from taxcite import db as db_module
from taxcite.chunk import Chunk
from taxcite.db import (
    count_chunks,
    load_records,
    prune_chunks,
    record_load,
    run_migration,
    search_chunks,
    stored_chunks,
    upsert_chunk,
)

CHUNK_A = Chunk(pub_id="p501", ordinal=0, first_page=1, last_page=2, text="standard deduction text")
EMBEDDING_A = [0.1] * 1024


def _make_conn(rows=None):
    conn = MagicMock()
    cursor = MagicMock()
    cursor.__enter__ = lambda s: cursor
    cursor.__exit__ = MagicMock(return_value=False)
    cursor.fetchall.return_value = rows or []
    conn.cursor.return_value = cursor
    return conn, cursor


@pytest.fixture(autouse=True)
def _reset_pool_singleton():
    """The connection pool is a module-level singleton; isolate tests from it."""
    db_module._pool = None
    yield
    db_module._pool = None


def test_run_migration_executes_sql():
    conn, cursor = _make_conn()
    run_migration(conn)
    sql = cursor.execute.call_args[0][0]
    assert "CREATE TABLE IF NOT EXISTS chunks" in sql
    assert "vector(1024)" in sql
    conn.commit.assert_called_once()


def test_upsert_chunk_passes_numpy_array():
    conn, cursor = _make_conn()
    upsert_chunk(conn, CHUNK_A, EMBEDDING_A)
    args = cursor.execute.call_args[0][1]
    assert args[0] == "p501"
    assert args[1] == 0
    assert isinstance(args[5], np.ndarray)
    assert args[5].shape == (1024,)
    conn.commit.assert_called_once()


def test_upsert_chunk_skips_commit_when_batching():
    conn, _ = _make_conn()
    upsert_chunk(conn, CHUNK_A, EMBEDDING_A, commit=False)
    conn.commit.assert_not_called()


def test_search_chunks_returns_chunk_list():
    rows = [("p501", 0, 1, 2, "standard deduction text")]
    conn, _ = _make_conn(rows=rows)
    result = search_chunks(conn, EMBEDDING_A, top_k=3)
    assert len(result) == 1
    assert result[0] == CHUNK_A


def test_search_chunks_with_pub_filter():
    conn, cursor = _make_conn(rows=[])
    search_chunks(conn, EMBEDDING_A, top_k=3, pub_ids=["p501"])
    sql = cursor.execute.call_args[0][0]
    assert "pub_id = ANY" in sql


def test_count_chunks_returns_dict():
    rows = [("p501", 42), ("p590a", 18)]
    conn, _ = _make_conn(rows=rows)
    result = count_chunks(conn)
    assert result == {"p501": 42, "p590a": 18}


def test_stored_chunks_compare_equal_to_freshly_cut_ones():
    conn, _ = _make_conn(rows=[("p501", 0, 1, 2, "standard deduction text")])
    assert stored_chunks(conn, "p501") == [CHUNK_A]


def test_load_records_keep_the_year_and_count():
    conn, _ = _make_conn(rows=[("p501", "2024", 42), ("p17", None, 0)])
    assert load_records(conn) == {"p501": ("2024", 42), "p17": (None, 0)}


def test_record_load_leaves_the_commit_to_the_caller():
    conn, cursor = _make_conn()
    record_load(conn, "p501", "2024", 42)
    assert cursor.execute.call_args[0][1] == ("p501", "2024", 42)
    conn.commit.assert_not_called()


def test_prune_chunks_deletes_orphan_ordinals():
    conn, cursor = _make_conn()
    cursor.rowcount = 3
    deleted = prune_chunks(conn, "p501", keep_count=10)
    sql, params = cursor.execute.call_args[0]
    assert "DELETE FROM chunks" in sql
    assert "ordinal >= %s" in sql
    assert params == ("p501", 10)
    assert deleted == 3
    conn.commit.assert_called_once()


def test_prune_chunks_skips_commit_when_batching():
    conn, cursor = _make_conn()
    cursor.rowcount = 3
    prune_chunks(conn, "p501", keep_count=10, commit=False)
    conn.commit.assert_not_called()


# connection pool


def test_get_connection_creates_pool_once_and_acquires_from_it(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost/taxcite")
    conn, _ = _make_conn()
    pool_instance = MagicMock()
    pool_instance.getconn.return_value = conn
    with (
        patch(
            "taxcite.db.psycopg2.pool.ThreadedConnectionPool", return_value=pool_instance
        ) as MockPool,
        patch("taxcite.db.register_vector") as mock_register,
    ):
        result = db_module.get_connection()
        db_module.get_connection()

    MockPool.assert_called_once_with(1, 10, "postgresql://user:pass@localhost/taxcite")
    assert pool_instance.getconn.call_count == 2
    assert result is conn
    mock_register.assert_called_with(conn)


def test_release_connection_returns_conn_to_pool_instead_of_closing(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost/taxcite")
    conn, _ = _make_conn()
    pool_instance = MagicMock()
    pool_instance.getconn.return_value = conn
    with (
        patch("taxcite.db.psycopg2.pool.ThreadedConnectionPool", return_value=pool_instance),
        patch("taxcite.db.register_vector"),
    ):
        acquired = db_module.get_connection()
        db_module.release_connection(acquired)

    pool_instance.putconn.assert_called_once_with(conn)
    conn.close.assert_not_called()


def test_a_connection_killed_by_a_restart_gives_its_slot_back(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost/taxcite")
    dead, cursor = _make_conn()
    cursor.execute.side_effect = psycopg2.OperationalError("server closed the connection")
    pool_instance = MagicMock()
    pool_instance.getconn.return_value = dead
    with patch("taxcite.db.psycopg2.pool.ThreadedConnectionPool", return_value=pool_instance):
        with pytest.raises(psycopg2.OperationalError):
            db_module.get_connection()

    pool_instance.putconn.assert_called_once_with(dead)


def test_release_connection_without_a_pool_closes_directly():
    conn = MagicMock()
    db_module.release_connection(conn)
    conn.close.assert_called_once()


def test_close_pool_closes_all_connections_and_clears_singleton(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@localhost/taxcite")
    conn, _ = _make_conn()
    pool_instance = MagicMock()
    pool_instance.getconn.return_value = conn
    with (
        patch("taxcite.db.psycopg2.pool.ThreadedConnectionPool", return_value=pool_instance),
        patch("taxcite.db.register_vector"),
    ):
        db_module.get_connection()
        db_module.close_pool()

    pool_instance.closeall.assert_called_once()
    assert db_module._pool is None


def test_close_pool_is_safe_before_any_pool_exists(monkeypatch):
    from taxcite import db

    monkeypatch.setattr(db, "_pool", None)
    # Called from the shutdown hook, which runs whether or not a request ever
    # borrowed a connection.
    db.close_pool()
    assert db._pool is None


def test_get_pool_rechecks_after_taking_the_lock(monkeypatch):
    from taxcite import db

    monkeypatch.setattr(db, "_pool", None)
    built = []

    class _LockThatLosesTheRace:
        """Stands in for another thread finishing the build while we waited."""

        def __enter__(self):
            db._pool = "pool-from-the-other-thread"
            return self

        def __exit__(self, *a):
            return False

    def should_not_be_called(*args, **kwargs):
        built.append(args)
        return "second-pool"

    monkeypatch.setattr(db, "_pool_lock", _LockThatLosesTheRace())
    monkeypatch.setattr(db.psycopg2.pool, "ThreadedConnectionPool", should_not_be_called)

    assert db._get_pool() == "pool-from-the-other-thread"
    # Without the second check this opens a whole extra pool of connections,
    # and the first one is then unreachable and never closed.
    assert built == []
