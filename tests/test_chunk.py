from taxcite.chunk import TARGET_CHARS, Chunk, chunk_pages
from taxcite.parse import Page


def page(number, *paragraphs):
    return Page(number=number, text="\n\n".join(paragraphs))


class TestChunkPages:
    def test_small_input_yields_single_chunk(self):
        chunks = chunk_pages("p501", [page(1, "First paragraph.", "Second one.")])
        assert len(chunks) == 1
        assert chunks[0] == Chunk(
            pub_id="p501",
            ordinal=0,
            first_page=1,
            last_page=1,
            text="First paragraph.\n\nSecond one.",
        )

    def test_empty_pages_yield_no_chunks(self):
        assert chunk_pages("p501", [page(1, ""), page(2, "   ")]) == []

    def test_splits_when_over_target(self):
        big = "x" * (TARGET_CHARS // 2)
        chunks = chunk_pages("p17", [page(1, big, big, big)])
        assert len(chunks) >= 2

    def test_neighbors_share_one_paragraph_of_overlap(self):
        paras = [f"paragraph {i} " + "y" * 700 for i in range(5)]
        chunks = chunk_pages("p17", [page(1, *paras)])
        assert len(chunks) >= 2
        first_tail = chunks[0].text.split("\n\n")[-1]
        second_head = chunks[1].text.split("\n\n")[0]
        assert first_tail == second_head

    def test_page_range_spans_source_pages(self):
        big = "z" * 900
        chunks = chunk_pages("p936", [page(3, big), page(4, big), page(5, big)])
        assert chunks[0].first_page == 3
        assert chunks[-1].last_page == 5
        for chunk in chunks:
            assert chunk.first_page <= chunk.last_page

    def test_ordinals_are_sequential(self):
        big = "w" * 900
        chunks = chunk_pages("p17", [page(1, big, big, big, big)])
        assert [c.ordinal for c in chunks] == list(range(len(chunks)))

    def test_pdf_style_page_without_blank_lines_still_hits_target(self):
        # extract_text output: hundreds of short lines, no blank-line breaks
        lines = "\n".join(f"line {i} of dense two-column body text." for i in range(400))
        chunks = chunk_pages("p501", [page(1, lines)])
        assert len(chunks) > 1
        assert all(len(c.text) <= TARGET_CHARS * 1.5 for c in chunks)

    def test_paragraph_larger_than_target_becomes_own_chunk(self):
        huge = "q" * (TARGET_CHARS * 2)
        chunks = chunk_pages("p17", [page(1, "small intro.", huge, "small outro.")])
        assert any(huge in c.text for c in chunks)


def test_every_tail_carries_something_the_previous_chunk_lacks():
    from taxcite.chunk import MIN_CHARS

    # The invariant that makes a pure-overlap guard unnecessary. Two pages that
    # pack past the target so a flush happens, then a short trailing paragraph.
    big = "A" * (TARGET_CHARS - 50)
    short_tail = "B" * (MIN_CHARS - 20)
    pages = [Page(number=1, text=f"{big}\n\n{short_tail}\n\n{'C' * 300}")]

    chunks = chunk_pages("p936", pages)

    assert len(chunks) > 1
    for prev, tail in zip(chunks, chunks[1:], strict=False):
        assert tail.text != prev.text
        assert tail.text not in prev.text


def test_a_short_tail_still_survives_as_the_only_chunk():
    # Same shortness, but nothing preceded it, so dropping it would lose the
    # document's only text.
    pages = [Page(number=1, text="C" * 40)]

    chunks = chunk_pages("p936", pages)

    assert len(chunks) == 1
    assert chunks[0].text == "C" * 40


def test_pack_lines_skips_blank_lines_inside_an_oversized_block():
    from taxcite.chunk import MAX_PARAGRAPH_CHARS, _pack_lines

    block = "\n".join(["x" * 100, "", "   ", "y" * 100])

    pieces = _pack_lines(block)

    # A PDF column often arrives with stray blank lines. Keeping them would
    # spend the paragraph budget on nothing.
    assert pieces == ["\n".join(["x" * 100, "y" * 100])]
    assert all(line.strip() for p in pieces for line in p.splitlines())
    assert len(pieces[0]) <= MAX_PARAGRAPH_CHARS


def test_pack_lines_on_nothing_but_blank_lines_returns_nothing():
    from taxcite.chunk import _pack_lines

    assert _pack_lines("\n\n   \n") == []
