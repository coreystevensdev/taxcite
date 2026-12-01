"""Shared fixtures.

The degraded-state flags on the server module are process-global on purpose:
each one records what the last real call observed, not what a probe guessed. So
they leak between tests, and that leak used to be invisible because /ask cleared
both as a side effect. Removing that clear exposed it, which is the honest
version: isolation here was load-order luck.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def reset_degraded_flags():
    from taxcite import server

    server._billing.update({"blocked": False, "at": None})
    server._capped.update({"tripped": False, "at": None})
    yield
