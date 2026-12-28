"""load_publication: what one publication costs, and what it leaves on record."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from taxcite import ingest
from taxcite.chunk import Chunk
from taxcite.manifest import CORPUS, TAX_YEAR

PUB = CORPUS[0]
CHUNKS = [
    Chunk(pub_id=PUB.pub_id, ordinal=i, first_page=1, last_page=1, text=f"passage {i}")
    for i in range(3)
]


@pytest.fixture
def load(monkeypatch):
    """Run load_publication on these chunks, with these already stored."""

    def run(chunks, stored):
        embed = MagicMock(return_value=[[0.0] * 1024 for _ in chunks])
        db = MagicMock()
        db.stored_chunks.return_value = stored
        monkeypatch.setattr(ingest, "fetch_publication", lambda pub: "ignored-path")
        monkeypatch.setattr(ingest, "parse_pdf", lambda path: [])
        monkeypatch.setattr(ingest, "chunk_pages", lambda pub_id, pages: chunks)
        monkeypatch.setattr(ingest, "embed_texts", embed)
        monkeypatch.setattr(ingest, "db", db)
        conn = MagicMock()
        ingest.load_publication(conn, PUB)
        conn.commit.assert_called_once()
        return conn, db, embed

    return run


def test_unchanged_text_is_not_paid_for_twice(load):
    conn, db, embed = load(CHUNKS, stored=list(CHUNKS))

    embed.assert_not_called()
    db.upsert_chunk.assert_not_called()
    db.record_load.assert_called_once_with(conn, PUB.pub_id, TAX_YEAR, 3)


@pytest.mark.parametrize("stored", [[], CHUNKS[:2], [*CHUNKS, CHUNKS[0]]])
def test_changed_text_is_embedded(load, stored):
    _, db, embed = load(CHUNKS, stored=stored)

    embed.assert_called_once_with(["passage 0", "passage 1", "passage 2"])
    assert db.upsert_chunk.call_count == 3


def test_a_pdf_without_readable_text_is_recorded_as_loaded(load):
    conn, db, embed = load([], stored=[])

    embed.assert_not_called()
    db.record_load.assert_called_once_with(conn, PUB.pub_id, TAX_YEAR, 0)
