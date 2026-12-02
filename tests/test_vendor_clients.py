"""The two lazy Voyage clients.

Both are process-wide singletons built on first use. Constructing one does not
call out, which is why these can run without a key that works, but the
construction is the only thing that reads VOYAGE_API_KEY and a second client
would mean a second connection pool per worker.
"""

from __future__ import annotations

import pytest

from taxcite import embed, rerank


@pytest.mark.parametrize("module", [embed, rerank], ids=["embed", "rerank"])
def test_the_client_is_built_once_and_reused(monkeypatch, module):
    monkeypatch.setenv("VOYAGE_API_KEY", "test-key")
    monkeypatch.setattr(module, "_client", None)

    first = module._get_client()
    second = module._get_client()

    assert first is second


@pytest.mark.parametrize("module", [embed, rerank], ids=["embed", "rerank"])
def test_a_missing_key_fails_at_construction(monkeypatch, module):
    monkeypatch.delenv("VOYAGE_API_KEY", raising=False)
    monkeypatch.setattr(module, "_client", None)

    # os.environ[...] rather than .get, so an unset key is a KeyError here
    # instead of a 401 from Voyage several frames later.
    with pytest.raises(KeyError):
        module._get_client()
