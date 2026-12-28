"""fetch_publication: content-hash change detection, and refusing a non-PDF.

The IRS serves an HTML notice with a 200 for a publication that moved or was
withdrawn. A status check alone would write that page to a .pdf and the failure
would surface two stages later, inside the parser, pointing at the wrong thing.
"""

from __future__ import annotations

import json

import httpx
import pytest

from taxcite.fetch import FetchError, _read_meta, fetch_publication
from taxcite.manifest import Publication

PDF = b"%PDF-1.7\nbody\n%%EOF\n"
OTHER_PDF = b"%PDF-1.7\nrevised\n%%EOF\n"


@pytest.fixture
def pub():
    return Publication(pub_id="p936", title="Home Mortgage Interest Deduction")


def test_a_fresh_fetch_writes_the_pdf_and_its_sidecar(httpx_mock, tmp_path, pub):
    httpx_mock.add_response(url=pub.url, content=PDF)

    target = fetch_publication(pub, data_dir=tmp_path)

    assert target.read_bytes() == PDF
    meta = json.loads((tmp_path / "p936.meta.json").read_text())
    assert meta["pub_id"] == "p936"
    assert meta["bytes"] == len(PDF)
    # No prior sidecar, so this is a first download rather than a revision.
    assert meta["changed"] is False


def test_unchanged_content_is_not_rewritten(httpx_mock, tmp_path, pub):
    httpx_mock.add_response(url=pub.url, content=PDF)
    first = fetch_publication(pub, data_dir=tmp_path)
    meta_before = (tmp_path / "p936.meta.json").read_text()

    httpx_mock.add_response(url=pub.url, content=PDF)
    second = fetch_publication(pub, data_dir=tmp_path)

    # Fourteen publications are re-fetched on every ingest. Rewriting an
    # identical file would reset fetched_at and lose the only record of when
    # the IRS last actually revised it.
    assert second == first
    assert (tmp_path / "p936.meta.json").read_text() == meta_before


def test_revised_content_is_written_and_marked_changed(httpx_mock, tmp_path, pub):
    httpx_mock.add_response(url=pub.url, content=PDF)
    fetch_publication(pub, data_dir=tmp_path)

    httpx_mock.add_response(url=pub.url, content=OTHER_PDF)
    target = fetch_publication(pub, data_dir=tmp_path)

    assert target.read_bytes() == OTHER_PDF
    meta = json.loads((tmp_path / "p936.meta.json").read_text())
    assert meta["changed"] is True


def test_a_matching_sidecar_with_no_pdf_still_downloads(httpx_mock, tmp_path, pub):
    httpx_mock.add_response(url=pub.url, content=PDF)
    target = fetch_publication(pub, data_dir=tmp_path)
    target.unlink()

    httpx_mock.add_response(url=pub.url, content=PDF)
    again = fetch_publication(pub, data_dir=tmp_path)

    # The digest matches, so only the target.exists() half of the guard stands
    # between a deleted PDF and an ingest that reads nothing. The sidecar is
    # keyed on pub_id while the PDF carries the tax year, so they do go out of
    # step on a TAXCITE_TAX_YEAR change.
    assert again.read_bytes() == PDF


def test_a_non_pdf_body_is_refused_even_with_a_200(httpx_mock, tmp_path, pub):
    httpx_mock.add_response(url=pub.url, content=b"<html>Page Not Found</html>")

    with pytest.raises(FetchError, match="did not return a PDF"):
        fetch_publication(pub, data_dir=tmp_path)

    # Nothing written, so the next run retries rather than parsing an HTML
    # notice named p936--2024.pdf.
    assert list(tmp_path.iterdir()) == []


def test_a_non_200_names_the_status(httpx_mock, tmp_path, pub):
    httpx_mock.add_response(url=pub.url, status_code=503, content=PDF)

    with pytest.raises(FetchError, match="returned 503"):
        fetch_publication(pub, data_dir=tmp_path)


def test_a_download_that_times_out_is_a_fetch_error(httpx_mock, tmp_path, pub):
    httpx_mock.add_exception(httpx.ReadTimeout("too slow"))

    # httpx's errors descend from Exception, so ingest used to miss this one.
    with pytest.raises(FetchError, match="could not be downloaded"):
        fetch_publication(pub, data_dir=tmp_path)


def test_read_meta_tolerates_a_missing_or_corrupt_sidecar(tmp_path):
    assert _read_meta(tmp_path / "absent.meta.json") is None

    corrupt = tmp_path / "corrupt.meta.json"
    corrupt.write_text("{not json")
    # A half-written sidecar from an interrupted run reads as "no prior fetch",
    # which re-downloads. Raising here would wedge ingest until someone
    # deleted the file by hand.
    #
    # Note: the `if not path.exists()` fast path survives deletion. read_text
    # on a missing file raises FileNotFoundError, which is an OSError, which
    # the except below already catches, so both routes return None and no
    # input separates them.
    assert _read_meta(corrupt) is None
