"""What the page shows, by running its own script in Node.

There is no build step and no browser test, so nothing here used to notice that
a finished answer cited "Pub. p936", or that a question asked before /status
replied was told answering is not configured.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

# Not in CI, where a runner without Node has to fail and not quietly skip these.
pytestmark = pytest.mark.skipif(
    not shutil.which("node") and not os.getenv("CI"), reason="needs Node"
)

_REPORT = Path(__file__).resolve().parent.parent / "eval" / "report.json"
_PAUSED = {
    "status": "awaiting_review",
    "thread_id": "t1",
    "chunks_preview": [{"pub_id": "p936", "pages": "p.2", "text": "Mortgage interest rules."}],
}
_FINISHED = {
    "status": "complete",
    "answer": "Yes.",
    "citations": [{"pub_id": "p936", "first_page": 2, "last_page": 2}],
}


def _use_the_page(
    status: list, *presses: str, ask=((200, _PAUSED),), resume=((200, _FINISHED),)
) -> list[dict]:
    """Ask a question, press each button in turn, and return what shows after every step.

    `status` is what /status says each time it is read, None for no usable reply. The
    last of any replies repeats.
    """
    page = {
        "question": json.loads(_REPORT.read_text())["per_question"][0]["user_input"],
        "presses": presses,
        "replies": {
            "/status": [(200, {"answering": word}) if word else (502, None) for word in status],
            "/ask": ask,
            "/ask/resume": resume,
        },
    }
    script = Path(__file__).with_name("page_script.js")
    done = subprocess.run(
        ["node", script, json.dumps(page)], capture_output=True, text=True, timeout=30
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_question_asked_before_status_replies_still_gets_a_live_answer():
    [shown] = _use_the_page(["live"])

    assert shown["asked"]
    assert shown["mode"] == "paused for review"


def test_a_page_opened_early_goes_live_once_the_server_is_ready():
    early, later = _use_the_page(["not_ready", "live"], "ask")

    assert early["mode"] == "recorded"
    assert later["mode"] == "paused for review"


def test_a_finished_answer_names_its_publication_the_way_the_irs_does():
    assert "Pub. 936 p.2" in _use_the_page(["live"], "approve")[-1]["cites"]


@pytest.mark.parametrize(
    "failure,reason",
    [
        ((503, {"detail": "Database unavailable. Retry shortly."}), "Database unavailable"),
        ((0, None), "did not complete"),
    ],
)
def test_a_failed_approval_keeps_the_buttons_for_another_try(failure, reason):
    _, failed, finished = _use_the_page(
        ["live"], "approve", "approve", resume=[failure, (200, _FINISHED)]
    )

    assert reason in failed["note"]
    assert failed["buttons"]
    assert finished["mode"] == "generated"


def test_declining_after_a_failed_approval_does_not_say_nothing_was_spent():
    """An answer that was cut off had been paid for."""
    cut_off = (500, {"detail": "Graph resume failed. Check server logs."})
    cancelled = (200, {"status": "complete", "answer": "Review cancelled.", "citations": []})
    shown = _use_the_page(["live"], "approve", "decline", resume=[cut_off, cancelled])[-1]

    assert shown["mode"] == "declined"
    assert "spent" not in shown["why"]


_OTHER = {**_PAUSED, "chunks_preview": [{"pub_id": "p501", "pages": "p.9", "text": "Dependents."}]}


def test_a_slow_first_question_does_not_replace_the_second():
    [*_, second, late] = _use_the_page(
        ["live"], "suggestion", "slow reply", ask=[(200, _OTHER, "slow"), (200, _PAUSED)]
    )

    assert "Pub. 936" in second["cites"]
    assert late == second
    assert late["go"] == "Ask"


def test_a_slow_answer_does_not_replace_the_next_question():
    [*_, second, late] = _use_the_page(
        ["live"], "approve", "suggestion", "slow reply", resume=[(200, _FINISHED, "slow")]
    )

    assert second["mode"] == "paused for review"
    assert late == second


def test_a_slow_failure_does_not_replace_the_next_question():
    [*_, second, late] = _use_the_page(
        ["live"], "suggestion", "slow reply", ask=[(503, {"detail": "down"}, "slow"), (200, _PAUSED)]
    )

    assert late == second


def test_a_question_being_replaced_can_no_longer_be_approved():
    [*_, asking, _] = _use_the_page(
        ["live"], "suggestion", "slow reply", ask=[(200, _PAUSED), (200, _PAUSED, "slow")]
    )

    assert not asking["buttons"]


def test_a_question_the_server_no_longer_holds_loses_its_buttons():
    gone = (404, {"detail": "No interrupted run found for this thread_id."})
    shown = _use_the_page(["live"], "approve", resume=[gone])[-1]

    assert shown["mode"] == "unavailable"
    assert not shown["buttons"]


@pytest.mark.parametrize(
    "answering,reason",
    [
        ("not_configured", "not configured"),
        ("database_down", "cannot reach its database"),
        ("not_ready", "has not finished loading"),
        ("no_credits", "out of model credits"),
        ("capped", "spending limit"),
        ("key_rejected", "turned down its key"),
        (None, "could not check"),
    ],
)
def test_a_recorded_answer_gives_the_real_reason_nothing_ran(answering, reason):
    [shown] = _use_the_page([answering])

    assert not shown["asked"]
    assert shown["mode"] == "recorded"
    assert reason in shown["why"]
