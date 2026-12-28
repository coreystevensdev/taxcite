"""Database layer: pgvector schema, upsert, and cosine-similarity search."""
from __future__ import annotations

import os
import threading

import numpy as np
import psycopg2
import psycopg2.extensions
import psycopg2.pool
from pgvector.psycopg2 import register_vector

from taxcite import manifest
from taxcite.chunk import Chunk

_pool: psycopg2.pool.ThreadedConnectionPool | None = None
_pool_lock = threading.Lock()

_MIGRATION = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id          SERIAL PRIMARY KEY,
    pub_id      TEXT    NOT NULL,
    ordinal     INTEGER NOT NULL,
    first_page  INTEGER NOT NULL,
    last_page   INTEGER NOT NULL,
    text        TEXT    NOT NULL,
    embedding   vector(1024),
    UNIQUE (pub_id, ordinal)
);

-- HNSW, not IVFFlat. This statement runs at migration time, before a single row
-- exists, and IVFFlat derives its centroids from the data present when the index
-- is built: on an empty table it gets none, and a query then probes one
-- meaningless list out of a hundred. That is not a slow search, it is a wrong
-- one. Measured on the real corpus, a question whose answer sits in p936 returned
-- 0 rows through the index and the correct 8 with enable_indexscan off.
--
-- lists = 100 was wrong for this corpus regardless. pgvector suggests rows/1000,
-- so about 4 for 3.6k chunks, and 100 lists over 3,628 rows leaves ~36 vectors
-- each while the default probes = 1 scans exactly one of them.
--
-- HNSW builds incrementally, needs no training pass, and does not care that the
-- table is empty when the index is created.
CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- What each publication was loaded from. A null year is one the first load has
-- not reached. No row at all is one added to the corpus since, and answers do
-- not wait for it.
CREATE TABLE IF NOT EXISTS publications (
    pub_id      TEXT PRIMARY KEY,
    tax_year    TEXT,
    chunk_count INTEGER NOT NULL
);

-- Runs once, while the table is empty. Chunks that are already stored count as
-- this year's, so a database older than this table is not embedded again.
INSERT INTO publications (pub_id, tax_year, chunk_count)
SELECT corpus.pub_id, CASE WHEN count(chunks.id) > 0 THEN %(tax_year)s END, count(chunks.id)
FROM unnest(%(corpus)s) AS corpus (pub_id)
LEFT JOIN chunks USING (pub_id)
WHERE NOT EXISTS (SELECT 1 FROM publications)
GROUP BY corpus.pub_id
ON CONFLICT DO NOTHING;
"""


def _get_pool() -> psycopg2.pool.ThreadedConnectionPool:
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                # ThreadedConnectionPool because requests are served from FastAPI's
                # worker threadpool and the background ingest thread borrows from
                # the same pool concurrently. 10 max covers the /ask (10/min) and
                # /ask/resume (20/min) rate limits plus one ingest connection.
                _pool = psycopg2.pool.ThreadedConnectionPool(
                    1, 10, os.environ["DATABASE_URL"]
                )
    return _pool


def get_connection() -> psycopg2.extensions.connection:
    conn = _get_pool().getconn()
    try:
        # register_vector needs the vector type to exist first, so a brand-new
        # database (no prior run_migration call) would otherwise fail to connect.
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        conn.commit()
        register_vector(conn)
    except psycopg2.Error:
        # A Postgres restart leaves a dead connection in the pool, and one that is
        # never handed back holds its slot for good.
        release_connection(conn)
        raise
    return conn


def release_connection(conn: psycopg2.extensions.connection) -> None:
    """Return a connection to the pool instead of closing the socket. Use this,
    not conn.close(), everywhere get_connection() is used."""
    if _pool is not None:
        _pool.putconn(conn)
    else:
        conn.close()


def close_pool() -> None:
    """Close every pooled connection. Call on process shutdown."""
    global _pool
    if _pool is not None:
        _pool.closeall()
        _pool = None


def run_migration(conn: psycopg2.extensions.connection) -> None:
    with conn.cursor() as cur:
        cur.execute(
            _MIGRATION,
            {"tax_year": manifest.TAX_YEAR, "corpus": [pub.pub_id for pub in manifest.CORPUS]},
        )
    conn.commit()


def upsert_chunk(
    conn: psycopg2.extensions.connection,
    chunk: Chunk,
    embedding: list[float],
    commit: bool = True,
) -> None:
    # commit=False lets a caller batch a whole publication's chunks into one
    # transaction instead of committing after every row.
    vec = np.array(embedding, dtype=np.float32)
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO chunks (pub_id, ordinal, first_page, last_page, text, embedding)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (pub_id, ordinal) DO UPDATE SET
                first_page = EXCLUDED.first_page,
                last_page  = EXCLUDED.last_page,
                text       = EXCLUDED.text,
                embedding  = EXCLUDED.embedding
            """,
            (chunk.pub_id, chunk.ordinal, chunk.first_page, chunk.last_page, chunk.text, vec),
        )
    if commit:
        conn.commit()


def prune_chunks(
    conn: psycopg2.extensions.connection,
    pub_id: str,
    keep_count: int,
    commit: bool = True,
) -> int:
    """Drop orphan rows left when a re-ingest yields fewer chunks than before.

    Ordinals are positional (0..keep_count-1), so upsert overwrites the current
    range but never touches higher ordinals from a prior, longer run. Those
    stale rows keep their old embeddings and would pollute search. keep_count=0
    clears the publication entirely. commit=False folds this into the same
    transaction as the upsert_chunk calls that preceded it for this pub.
    """
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM chunks WHERE pub_id = %s AND ordinal >= %s",
            (pub_id, keep_count),
        )
        deleted = cur.rowcount
    if commit:
        conn.commit()
    return deleted


def search_chunks(
    conn: psycopg2.extensions.connection,
    embedding: list[float],
    top_k: int = 8,
    pub_ids: list[str] | None = None,
) -> list[Chunk]:
    vec = np.array(embedding, dtype=np.float32)
    with conn.cursor() as cur:
        if pub_ids:
            cur.execute(
                """
                SELECT pub_id, ordinal, first_page, last_page, text
                FROM chunks
                WHERE pub_id = ANY(%s)
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (pub_ids, vec, top_k),
            )
        else:
            cur.execute(
                """
                SELECT pub_id, ordinal, first_page, last_page, text
                FROM chunks
                ORDER BY embedding <=> %s
                LIMIT %s
                """,
                (vec, top_k),
            )
        rows = cur.fetchall()
    return [
        Chunk(pub_id=r[0], ordinal=r[1], first_page=r[2], last_page=r[3], text=r[4])
        for r in rows
    ]


def stored_chunks(conn: psycopg2.extensions.connection, pub_id: str) -> list[Chunk]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT pub_id, ordinal, first_page, last_page, text
            FROM chunks
            WHERE pub_id = %s
            ORDER BY ordinal
            """,
            (pub_id,),
        )
        rows = cur.fetchall()
    return [
        Chunk(pub_id=r[0], ordinal=r[1], first_page=r[2], last_page=r[3], text=r[4])
        for r in rows
    ]


def record_load(
    conn: psycopg2.extensions.connection, pub_id: str, tax_year: str, chunk_count: int
) -> None:
    """Leaves the commit to the caller, so the record and the chunks land together."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO publications (pub_id, tax_year, chunk_count)
            VALUES (%s, %s, %s)
            ON CONFLICT (pub_id) DO UPDATE SET
                tax_year    = EXCLUDED.tax_year,
                chunk_count = EXCLUDED.chunk_count
            """,
            (pub_id, tax_year, chunk_count),
        )


def load_records(conn: psycopg2.extensions.connection) -> dict[str, tuple[str | None, int]]:
    """The tax year and chunk count each publication was last loaded with."""
    with conn.cursor() as cur:
        cur.execute("SELECT pub_id, tax_year, chunk_count FROM publications")
        return {row[0]: (row[1], int(row[2])) for row in cur.fetchall()}


def count_chunks(conn: psycopg2.extensions.connection) -> dict[str, int]:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT pub_id, COUNT(*) FROM chunks GROUP BY pub_id ORDER BY pub_id"
        )
        return {row[0]: int(row[1]) for row in cur.fetchall()}
