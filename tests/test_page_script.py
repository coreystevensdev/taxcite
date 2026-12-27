"""What the page shows, by running its own script in Node.

There is no build step and no browser test, so nothing here used to notice that
a finished answer cited "Pub. p936", or that a question asked before /status
replied was told answering is not configured.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="needs Node")

_REPORT = Path(__file__).resolve().parent.parent / "eval" / "report.json"
_CITATION = {"pub_id": "p936", "first_page": 2, "last_page": 2}


def _ask_the_page(answering: str | None) -> dict:
    replies = {
        "question": json.loads(_REPORT.read_text())["per_question"][0]["user_input"],
        "/status": answering and {"answering": answering},
        "/ask": {
            "status": "awaiting_review",
            "thread_id": "t1",
            "chunks_preview": [{"pub_id": "p936", "pages": "p.2", "text": "Mortgage interest rules."}],
        },
        "/ask/resume": {"status": "complete", "answer": "Yes.", "citations": [_CITATION]},
    }
    script = Path(__file__).with_name("page_script.js")
    done = subprocess.run(
        ["node", script, json.dumps(replies)], capture_output=True, text=True, timeout=30
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_question_asked_before_status_replies_still_gets_a_live_answer():
    shown = _ask_the_page("live")

    assert shown["asked"]
    assert shown["mode"] == "paused for review"


def test_a_finished_answer_names_its_publication_the_way_the_irs_does():
    assert "Pub. 936 p.2" in _ask_the_page("live")["cites"]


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
    shown = _ask_the_page(answering)

    assert not shown["asked"]
    assert shown["mode"] == "recorded"
    assert reason in shown["why"]
