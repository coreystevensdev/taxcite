"""The CLI's dispatch and its two thin commands.

cmd_ingest is exercised by test_main. These are the parts that were not:
argv parsing, the three dispatch arms, and the eval/serve wrappers whose whole
job is to hand their arguments on intact.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from taxcite import __main__ as cli


def _record(monkeypatch, name):
    seen = []
    monkeypatch.setattr(cli, name, lambda *args: seen.append(args) or 0)
    return seen


def test_cmd_eval_passes_both_paths_through_as_paths(monkeypatch):
    seen = {}

    def fake_run_eval(dataset_path, report_path):
        seen.update(dataset=dataset_path, report=report_path)

    monkeypatch.setattr("taxcite.eval_harness.run_eval", fake_run_eval)

    assert cli.cmd_eval("eval/dataset.jsonl", "eval/report.json") == 0

    # run_eval opens these, so a str would work until something called a Path
    # method on it. Converting here is the contract.
    assert seen["dataset"] == Path("eval/dataset.jsonl")
    assert seen["report"] == Path("eval/report.json")


def test_cmd_serve_hands_the_app_path_to_uvicorn(monkeypatch):
    seen = {}

    def fake_run(app, host, port, reload):
        seen.update(app=app, host=host, port=port, reload=reload)

    monkeypatch.setattr("uvicorn.run", fake_run)

    assert cli.cmd_serve("127.0.0.1", 9001) == 0

    assert seen == {
        "app": "taxcite.server:app",
        "host": "127.0.0.1",
        "port": 9001,
        # reload=True would spawn a second process that re-runs the lifespan,
        # so two ingest threads could start against one empty database.
        "reload": False,
    }


@pytest.mark.parametrize(
    "argv,fn,expected",
    [
        (["ingest"], "cmd_ingest", ([],)),
        (["ingest", "p936", "p17"], "cmd_ingest", (["p936", "p17"],)),
        (["eval"], "cmd_eval", ("eval/dataset.jsonl", "eval/report.json")),
        (
            ["eval", "--dataset", "d.jsonl", "--out", "r.json"],
            "cmd_eval",
            ("d.jsonl", "r.json"),
        ),
        (["serve"], "cmd_serve", ("0.0.0.0", 8000)),
        (["serve", "--host", "127.0.0.1", "--port", "9000"], "cmd_serve", ("127.0.0.1", 9000)),
    ],
    ids=["ingest", "ingest-pubs", "eval", "eval-paths", "serve", "serve-addr"],
)
def test_each_subcommand_reaches_its_own_function(monkeypatch, argv, fn, expected):
    seen = _record(monkeypatch, fn)
    monkeypatch.setattr("sys.argv", ["taxcite", *argv])

    assert cli.main() == 0

    assert seen == [expected]


def test_a_missing_command_is_an_error(monkeypatch):
    monkeypatch.setattr("sys.argv", ["taxcite"])

    # dest="command" is required, so argparse exits rather than falling off the
    # end of the dispatch chain.
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 2


def test_an_unrecognised_command_returns_a_failure_code(monkeypatch):
    import argparse

    # Unreachable through argparse, which is the point: required=True plus
    # three arms means nothing falls through. Patched here so main() stays a
    # total function, because an implicit None return would exit 0 and tell a
    # caller the work succeeded.
    monkeypatch.setattr(
        argparse.ArgumentParser,
        "parse_args",
        lambda self, *a, **kw: argparse.Namespace(command="nonsense"),
    )

    assert cli.main() == 1
