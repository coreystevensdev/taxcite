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

Read this before trying to regenerate it. The source is not in the repo and not
available upstream, so there is deliberately no path named here: it was a p936
revision cached 2026-07-04, 1353191 bytes, sha256
a4ef802b92ddd40ce2d00331b5012834dd274fd6ce74624586a1ea7dc31c32de, and the IRS has
since replaced it. Identify it by that hash if a copy turns up.

The corpus file an ingest produces today is a later revision and these assertions
do not hold against it. Measured: the sentence on page 5 moved, index 4 has no
mid-page gutter, and the single-column pages are 2, 5 and 10 instead of 6.
Regenerating from the current publication yields a fixture that fails four of
these five tests.

Which is the argument for pinning rather than fetching, now with evidence rather
than prediction: had these tests fetched p936 live they would be failing today,
and it would read as a parser regression instead of an upstream reflow.

Derived with pypdf 7.x:

    r = PdfReader(src); w = PdfWriter()
    for i in range(11): w.add_page(r.pages[i])
    for page in w.pages: page.replace_contents(page.get_contents())
    w.remove_images(); w.compress_identical_objects()

fixture  sha256 a12598acb4201e1b8749d0c4110420626b52d206bf287c2eba84e81a073d190e

So do not go looking for the old file. If this fixture has to be replaced, pick a
two-column page in whatever revision is current, re-derive, and rewrite the
assertions to match it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from taxcite.parse import ParseError, _columns, _gutter_x, parse_pdf

PUB = Path(__file__).parent / "fixtures" / "p936-first-11-pages.pdf"


def test_parses_every_page_with_1_based_numbers():
    pages = parse_pdf(PUB)
    assert len(pages) == 11
    assert [p.number for p in pages] == list(range(1, len(pages) + 1))


def test_a_damaged_pdf_is_a_parse_error(tmp_path):
    cut_short = tmp_path / "p936--2024.pdf"
    cut_short.write_bytes(PUB.read_bytes()[:50_000])

    # pdfplumber's own errors descend from Exception, so ingest used to miss them.
    with pytest.raises(ParseError, match="p936--2024.pdf could not be read"):
        parse_pdf(cut_short)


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
            n for n, page in enumerate(pdf.pages) if _gutter_x(page, 0.0, float(page.width)) is None
        ]
        assert single, "expected at least one single-column page in this pub"
        page = pdf.pages[single[0]]
        assert len(_columns(page, 0.0, float(page.width))) <= 1


class _FakePage:
    """Only extract_words is used by _gutter_x."""

    def __init__(self, words):
        self._words = words

    def extract_words(self):
        return self._words


def _words(n, x0, x1):
    return [{"x0": x0, "x1": x1} for _ in range(n)]


def test_gutter_needs_enough_words_to_be_worth_measuring():
    from taxcite.parse import _MIN_WORDS_FOR_COLUMNS

    # Deliberately a page that LOOKS two-column: two blocks of words with a
    # clear empty stripe between them. With too few words to trust, the answer
    # still has to be None, so a sparse title page is not read as two columns.
    sparse = [{"x0": 10.0 + i, "x1": 30.0 + i} for i in range(19)]
    sparse += [{"x0": 420.0 + i, "x1": 440.0 + i} for i in range(_MIN_WORDS_FOR_COLUMNS - 20)]
    assert len(sparse) < _MIN_WORDS_FOR_COLUMNS

    assert _gutter_x(_FakePage(sparse), 0.0, 600.0) is None

    # Control: the same layout with enough words does find the stripe, so the
    # None above is the word count and not the geometry.
    dense = sparse + [{"x0": 420.0, "x1": 440.0}, {"x0": 10.0, "x1": 30.0}]
    assert len(dense) >= _MIN_WORDS_FOR_COLUMNS
    assert _gutter_x(_FakePage(dense), 0.0, 600.0) is not None


def test_gutter_needs_a_span_wide_enough_to_have_a_middle():
    from taxcite.parse import _MIN_WORDS_FOR_COLUMNS

    # Plenty of words, all stacked at one x: the middle half of a zero-width
    # span is a single pixel, and the minimum of one point is not a trough.
    page = _FakePage(_words(_MIN_WORDS_FOR_COLUMNS + 5, 50.0, 50.5))

    assert _gutter_x(page, 0.0, 600.0) is None


def test_gutter_survives_an_extraction_with_no_measurable_ink():
    from taxcite.parse import _MIN_WORDS_FOR_COLUMNS

    # Every word reversed, x1 before x0. pdfplumber does not emit this, and a
    # probe over the real publication never reaches the guard, so the only way
    # in is a malformed extraction. Without it inked[0] is an IndexError rather
    # than a page that quietly falls back to single-column reading.
    page = _FakePage([{"x0": 80.0, "x1": 40.0} for _ in range(_MIN_WORDS_FOR_COLUMNS + 5)])

    assert _gutter_x(page, 0.0, 600.0) is None
