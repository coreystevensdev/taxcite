"""The corpus is addressed by tax year, not by whatever is current."""

from __future__ import annotations

import importlib

from taxcite import manifest


def test_urls_are_pinned_to_a_year_not_the_current_revision():
    pub = manifest.CORPUS[0]
    assert "/irs-prior/" in pub.url
    assert f"--{manifest.TAX_YEAR}.pdf" in pub.url
    # the unversioned path is what silently changed under the dataset
    assert "/irs-pdf/" not in pub.url


def test_cache_filename_carries_the_year():
    """Without this, switching TAX_YEAR reuses the other year's download and the
    corpus quietly disagrees with the URL it claims to come from."""
    pub = manifest.CORPUS[0]
    assert pub.filename == f"{pub.pub_id}--{manifest.TAX_YEAR}.pdf"


def test_tax_year_is_overridable(monkeypatch):
    monkeypatch.setenv("TAXCITE_TAX_YEAR", "2025")
    reloaded = importlib.reload(manifest)
    try:
        assert reloaded.TAX_YEAR == "2025"
        assert reloaded.CORPUS[0].url.endswith("--2025.pdf")
    finally:
        monkeypatch.delenv("TAXCITE_TAX_YEAR", raising=False)
        importlib.reload(manifest)


def test_every_publication_has_a_distinct_pinned_url():
    urls = [p.url for p in manifest.CORPUS]
    assert len(urls) == len(set(urls)) == 14


def test_get_publication_finds_a_pub_by_id():
    from taxcite.manifest import get_publication

    assert get_publication("p936").title == "Home Mortgage Interest Deduction"


def test_an_unknown_pub_id_lists_what_the_corpus_holds():
    import pytest

    from taxcite.manifest import CORPUS, get_publication

    with pytest.raises(KeyError) as exc:
        get_publication("p999")

    # Reached from `taxcite ingest p999`, where a typo is the likely cause, so
    # the message carries the whole corpus rather than only the rejection.
    message = str(exc.value)
    assert "p999" in message
    assert all(p.pub_id in message for p in CORPUS)
