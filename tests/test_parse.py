"""Column-aware PDF extraction.

These run against a real IRS publication rather than a synthetic fixture, because
the bug they cover only exists in real two-column layouts and a hand-built PDF
would encode whatever assumption the parser already makes.

The publication is committed rather than fetched. These assert exact sentences,
so they need a pinned document: fetching live would couple the suite to whatever
revision the IRS is serving that morning, and a reflow upstream would read as a
parser regression. They previously pointed at data/raw, which is gitignored, so
all five skipped on every CI run and only ever ran on a machine that happened to
have the corpus cached.

tests/fixtures/p936-first-11-pages.pdf is the first 11 pages of p936 with images
stripped, which is half the bytes of the full publication and preserves every
text object and coordinate the parser reads. 11 pages because the assertions need
page index 4 for the two-column case and a single-column page, which is index 6.

Read this before trying to regenerate it. The fixture comes from the revision
cached on 2026-07-04 at data/raw/p936.pdf, 1353191 bytes, sha256
a4ef802b92ddd40ce2d00331b5012834dd274fd6ce74624586a1ea7dc31c32de. That path is a
leftover from before Publication.filename put the tax year in the cache name, so
fetch_publication does not write it any more and a fresh ingest will not produce
it. The current corpus file is data/raw/p936--2024.pdf, a later revision, and
these assertions do not hold against it: the IRS reflowed the pub, so the
sentence on page 5 moved, index 4 has no mid-page gutter, and the single-column
pages are 2, 5 and 10 instead of 6. Regenerating from the current file produces a
fixture that fails four of these five tests.

Which is the argument for pinning rather than fetching, now with evidence: had
these tests fetched p936 live they would be failing today, and it would read as
a parser regression rather than an upstream reflow.

Derived with pypdf 7.x from that 2026-07-04 file:

    r = PdfReader(src); w = PdfWriter()
    for i in range(11): w.add_page(r.pages[i])
    for page in w.pages: page.replace_contents(page.get_contents())
    w.remove_images(); w.compress_identical_objects()

fixture  sha256 a12598acb4201e1b8749d0c4110420626b52d206bf287c2eba84e81a073d190e

If this fixture ever has to be replaced, the honest move is to pick a page in
whatever revision is current, re-derive, and rewrite the assertions to match it,
rather than hunting for the old file.
"""

from __future__ import annotations

from pathlib import Path

from taxcite.parse import _columns, _gutter_x, parse_pdf

PUB = Path(__file__).parent / "fixtures" / "p936-first-11-pages.pdf"


def test_parses_every_page_with_1_based_numbers():
    pages = parse_pdf(PUB)
    assert len(pages) == 11
    assert [p.number for p in pages] == list(range(1, len(pages) + 1))


def test_body_text_is_not_two_columns_zippered_together():
    """The original failure: pdfplumber reads across the page, so a line came back
    as the left column's sentence joined to the right column's unrelated one."""
    page = parse_pdf(PUB)[4]
    assert "Home destroyed. You may be able to continue treating" in page.text
    # the right column's text at that same vertical position, which used to be
    # appended onto the line above
    assert "Home destroyed. You may be able to continue treating Example." not in page.text


def test_sentences_run_on_within_a_column():
    page = parse_pdf(PUB)[4]
    assert (
        "your home as a qualified home even after it is destroyed in\n"
        "a fire, storm, tornado, earthquake, or other casualty."
    ) in page.text


def test_detects_the_gutter_on_a_two_column_page():
    import pdfplumber

    with pdfplumber.open(PUB) as pdf:
        page = pdf.pages[4]
        gutter = _gutter_x(page, 0.0, float(page.width))
        assert gutter is not None
        # near the middle, not out at a margin
        assert 0.4 < gutter / page.width < 0.6


def test_reports_one_column_when_there_is_no_gutter():
    """A page of full-width tables or a cover has no column break, and inventing
    one would split rows down the middle."""
    import pdfplumber

    with pdfplumber.open(PUB) as pdf:
        single = [
            n
            for n, page in enumerate(pdf.pages)
            if _gutter_x(page, 0.0, float(page.width)) is None
        ]
        assert single, "expected at least one single-column page in this pub"
        page = pdf.pages[single[0]]
        assert len(_columns(page, 0.0, float(page.width))) <= 1
