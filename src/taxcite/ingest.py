"""Load one publication into the vector store."""
from __future__ import annotations

import psycopg2
import psycopg2.extensions

from taxcite import db, manifest
from taxcite.chunk import Chunk, chunk_pages
from taxcite.embed import embed_texts
from taxcite.fetch import fetch_publication
from taxcite.parse import Page, parse_pdf


def load_publication(
    conn: psycopg2.extensions.connection, pub: manifest.Publication
) -> tuple[list[Page], list[Chunk]]:
    """Store the publication whole or not at all, and embed it only if its text changed."""
    pages = parse_pdf(fetch_publication(pub))
    chunks = chunk_pages(pub.pub_id, pages)
    try:
        if chunks != db.stored_chunks(conn, pub.pub_id):
            embeddings = embed_texts([c.text for c in chunks])
            for chunk, embedding in zip(chunks, embeddings):
                db.upsert_chunk(conn, chunk, embedding, commit=False)
            db.prune_chunks(conn, pub.pub_id, len(chunks), commit=False)
        # Recorded even with no chunks, or a PDF without readable text is fetched on every start.
        db.record_load(conn, pub.pub_id, manifest.TAX_YEAR, len(chunks))
        conn.commit()
    except psycopg2.Error:
        conn.rollback()
        raise
    return pages, chunks
