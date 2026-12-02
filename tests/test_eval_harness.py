from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from taxcite.eval_harness import _aggregate_metrics


class _FakeColumn:
    def __init__(self, values):
        self._values = values

    def mean(self):
        return sum(self._values) / len(self._values)


class _FakeFrame:
    """Stand-in for the DataFrame that EvaluationResult.to_pandas() returns."""

    def __init__(self, data):
        self._data = data

    @property
    def columns(self):
        return list(self._data)

    def __getitem__(self, key):
        return _FakeColumn(self._data[key])


class _FakeScores:
    def __init__(self, data):
        self._data = data

    def to_pandas(self):
        return _FakeFrame(self._data)


def test_aggregate_metrics_means_each_column():
    scores = _FakeScores(
        {
            "faithfulness": [1.0, 0.8],
            "answer_relevancy": [0.9, 0.7],
            "context_precision": [1.0, 1.0],
            "question": ["a", "b"],  # non-metric column is ignored
        }
    )
    result = _aggregate_metrics(scores)
    assert result == {
        "faithfulness": 0.9,
        "answer_relevancy": 0.8,
        "context_precision": 1.0,
    }


def test_aggregate_metrics_skips_missing_columns():
    scores = _FakeScores({"faithfulness": [0.5, 0.5]})
    assert _aggregate_metrics(scores) == {"faithfulness": 0.5}


def test_per_sample_metrics_keeps_each_question_score():
    """The report used to carry only column means, so comparing a retrieval change
    against a baseline could not be done as a paired test over the same questions."""
    pd = pytest.importorskip("pandas")  # arrives with the eval extra, not with dev

    from taxcite.eval_harness import _per_sample_metrics

    scores = MagicMock()
    scores.to_pandas.return_value = pd.DataFrame(
        {
            "faithfulness": [1.0, 0.5],
            "answer_relevancy": [0.8, 0.2],
            "context_precision": [0.9, 0.1],
        }
    )
    assert _per_sample_metrics(scores) == [
        {"faithfulness": 1.0, "answer_relevancy": 0.8, "context_precision": 0.9},
        {"faithfulness": 0.5, "answer_relevancy": 0.2, "context_precision": 0.1},
    ]


def test_per_sample_metrics_turns_nan_into_none():
    """Ragas leaves NaN where a metric could not be computed. json.dump writes that
    as bare NaN, which is not valid JSON and breaks anything reading the report."""
    pd = pytest.importorskip("pandas")  # arrives with the eval extra, not with dev

    from taxcite.eval_harness import _per_sample_metrics

    scores = MagicMock()
    scores.to_pandas.return_value = pd.DataFrame({"faithfulness": [float("nan")]})
    assert _per_sample_metrics(scores) == [{"faithfulness": None}]


def test_pinned_year_reads_the_tax_year_a_ground_truth_names():
    from taxcite.eval_harness import _pinned_year

    assert _pinned_year("For 2024, the standard deduction for a single filer is $14,600.") == "2024"
    assert _pinned_year("The 2025 tax year limit is higher.") == "2025"
    assert _pinned_year("Mortgage interest is deductible if the loan is secured.") is None


def test_corpus_tax_year_picks_the_year_the_corpus_is_about():
    from taxcite.eval_harness import corpus_tax_year

    chunks = ["for 2025 the limit is", "in 2025 taxpayers may", "2024 figures shown for comparison"]
    assert corpus_tax_year(chunks) == "2025"
    assert corpus_tax_year(["no years here at all"]) is None


def test_year_mismatch_is_what_makes_a_ground_truth_stale():
    """A dataset written against 2024 publications scores a correct refusal as a
    failure once the IRS serves the 2025 revision from the same URL."""
    from taxcite.eval_harness import _pinned_year, corpus_tax_year

    corpus = corpus_tax_year(["2025 " * 20, "2024"])
    assert corpus == "2025"
    pinned = _pinned_year("For 2024, the standard deduction for a single filer is $14,600.")
    assert pinned != corpus


class TestProvenance:
    """A published score with no model version and no revision cannot be compared
    against a later one: a difference could be the change you made or a model that
    moved under you. Resolving that ambiguity once cost a full baseline re-run."""

    def test_records_what_produced_the_numbers(self):
        from taxcite.eval_harness import _provenance

        p = _provenance()
        assert p["generated_at"].endswith("+00:00")
        assert p["generator_model"]
        assert p["judge_model"]
        # The corpus and the Ragas judge embed with different models; recording
        # one would misdescribe half the pipeline.
        assert p["corpus_embedding_model"] != p["judge_embedding_model"]
        assert isinstance(p["git_dirty"], bool)

    def test_honours_the_model_override(self, monkeypatch):
        from taxcite.eval_harness import _provenance

        monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5")
        assert _provenance()["generator_model"] == "claude-opus-5"

    def test_survives_a_missing_git(self, monkeypatch):
        """Reports still have to be writable outside a checkout, e.g. in a container."""
        import subprocess

        from taxcite import eval_harness

        def boom(*a, **k):
            raise FileNotFoundError("git")

        monkeypatch.setattr(subprocess, "run", boom)
        p = eval_harness._provenance()
        assert p["git_revision"] is None


class TestScoreCoverage:
    """Ragas returns NaN when a judge call fails, and pandas' mean skips NaN, so a
    run that lost most of its scores still reports a confident headline. One did:
    9/50, 14/50 and 7/50 scored, published as 0.9533 / 0.6766 / 0.9195, exit code
    0, no error logged. The surviving questions skewed high, so the broken run
    looked better than the healthy one it was compared against."""

    def test_counts_how_many_questions_actually_scored(self):
        from taxcite.eval_harness import _score_coverage

        per_question = [
            {"scores": {"faithfulness": 0.9, "context_precision": 1.0}},
            {"scores": {"faithfulness": None, "context_precision": 0.5}},
            {"scores": {"faithfulness": 0.8, "context_precision": None}},
        ]
        cov = _score_coverage(per_question)
        assert cov["faithfulness"] == {"scored": 2, "of": 3}
        assert cov["context_precision"] == {"scored": 2, "of": 3}

    def test_rejects_a_run_that_lost_most_of_its_scores(self):
        from taxcite.eval_harness import MIN_SCORE_COVERAGE, check_coverage

        per_question = [{"scores": {"faithfulness": 0.9 if i < 7 else None}} for i in range(50)]
        with pytest.raises(ValueError, match="faithfulness"):
            check_coverage(_cov(per_question))
        assert MIN_SCORE_COVERAGE > 0.5

    def test_accepts_a_run_that_lost_one_judge_call(self):
        """A single flaky judge reply should not throw away a 50-question run."""
        from taxcite.eval_harness import check_coverage

        per_question = [{"scores": {"faithfulness": None if i == 0 else 0.9}} for i in range(50)]
        check_coverage(_cov(per_question))


def _cov(per_question):
    from taxcite.eval_harness import _score_coverage

    return _score_coverage(per_question)


def _judge_response(usage_metadata=None, llm_output=None):
    """An LLMResult-shaped stand-in. SimpleNamespace rather than a class so the
    fixtures carry no mutable class attributes."""
    from types import SimpleNamespace

    generations = []
    if usage_metadata is not None:
        message = SimpleNamespace(usage_metadata=usage_metadata)
        generations = [[SimpleNamespace(message=message)]]
    return SimpleNamespace(generations=generations, llm_output=llm_output)


def test_judge_call_cost_prices_usage_metadata():
    from taxcite import cost
    from taxcite.eval_harness import judge_call_cost

    response = _judge_response(usage_metadata={"input_tokens": 1000, "output_tokens": 200})
    expected = (
        1000 * cost.ANTHROPIC_INPUT_COST_PER_TOKEN + 200 * cost.ANTHROPIC_OUTPUT_COST_PER_TOKEN
    )
    assert judge_call_cost(response) == expected


def test_judge_call_cost_falls_back_to_llm_output_and_legacy_names():
    from taxcite import cost
    from taxcite.eval_harness import judge_call_cost

    response = _judge_response(llm_output={"usage": {"prompt_tokens": 10, "completion_tokens": 5}})
    expected = 10 * cost.ANTHROPIC_INPUT_COST_PER_TOKEN + 5 * cost.ANTHROPIC_OUTPUT_COST_PER_TOKEN
    assert judge_call_cost(response) == expected


def test_judge_call_cost_raises_rather_than_pricing_an_unknown_shape():
    import pytest

    from taxcite import cost
    from taxcite.eval_harness import judge_call_cost

    with pytest.raises(cost.CostBudgetExceeded, match="no token usage"):
        judge_call_cost(_judge_response(llm_output={}))

    with pytest.raises(cost.CostBudgetExceeded, match="no recognised token counts"):
        judge_call_cost(_judge_response(llm_output={"usage": {"tokens_in": 1, "tokens_out": 2}}))


def _llm_result(reason_key=None, reason=None, generation_info=None):
    """An LLMResult-shaped stand-in carrying one generation."""
    from types import SimpleNamespace

    metadata = {reason_key: reason} if reason_key else {}
    generation = SimpleNamespace(
        generation_info=generation_info,
        message=SimpleNamespace(response_metadata=metadata),
    )
    flat = SimpleNamespace(generations=[[generation]])
    return SimpleNamespace(flatten=lambda: [flat])


def test_judge_finished_accepts_anthropics_end_turn():
    from taxcite.eval_harness import judge_finished

    # langchain-anthropic 1.7 sets finish_reason to Anthropic's own value, which
    # ragas 0.4 checks against OpenAI's list. This is the regression.
    assert judge_finished(_llm_result("finish_reason", "end_turn")) is True
    assert judge_finished(_llm_result("stop_reason", "end_turn")) is True


def test_judge_finished_still_rejects_a_truncated_response():
    from taxcite.eval_harness import judge_finished

    # The check exists for this case, so widening the vocabulary must not swallow it.
    assert judge_finished(_llm_result("finish_reason", "max_tokens")) is False
    assert judge_finished(_llm_result("stop_reason", "max_tokens")) is False


def test_judge_finished_keeps_the_openai_and_vertex_vocabulary():
    from taxcite.eval_harness import judge_finished

    for reason in ("stop", "STOP", "MAX_TOKENS", "eos_token"):
        assert judge_finished(_llm_result("finish_reason", reason)) is True


def test_judge_finished_defaults_to_finished_when_nothing_reports_a_reason():
    from taxcite.eval_harness import judge_finished

    assert judge_finished(_llm_result()) is True


def test_judge_finished_prefers_generation_info_when_present():
    from taxcite.eval_harness import judge_finished

    truncated = _llm_result(
        "finish_reason", "end_turn", generation_info={"finish_reason": "max_tokens"}
    )
    assert judge_finished(truncated) is False


def test_judge_cost_cap_raises_rather_than_logging():
    """langchain_core defaults BaseCallbackHandler.raise_error to False and only
    re-raises when it is True, so a cap that does not set it is a log line
    rather than a ceiling. Imported directly: _judge_llm needs langchain_anthropic
    from the eval extra, which the default CI sync does not install."""
    import pytest
    from langchain_core.callbacks.manager import handle_event

    from taxcite.eval_harness import JudgeCostCap

    assert JudgeCostCap.raise_error is True

    class _Boom(JudgeCostCap):
        def on_llm_end(self, response, **_kwargs):
            raise RuntimeError("cap tripped")

    with pytest.raises(RuntimeError, match="cap tripped"):
        handle_event([_Boom()], "on_llm_end", None, None)


class TestJudgeCostRecording:
    """What the judge cost has to survive the run that spent it.

    The first version of this was a logger.info per call and emitted nothing,
    because `python -m taxcite eval` configures no logging. These pin the
    replacement: the numbers reach the report.
    """

    def setup_method(self):
        from taxcite.eval_harness import reset_judge_costs

        reset_judge_costs()

    def test_reports_no_calls_rather_than_dividing_by_zero(self):
        from taxcite.eval_harness import judge_cost_stats

        assert judge_cost_stats() == {"calls": 0}

    def test_summarises_the_spread_the_cap_is_judged_against(self):
        from taxcite.eval_harness import JudgeCostCap, judge_cost_stats

        cap = JudgeCostCap()
        for tokens in (1000, 2000, 60000):
            cap.on_llm_end(
                _judge_response(usage_metadata={"input_tokens": tokens, "output_tokens": 10})
            )

        stats = judge_cost_stats()
        assert stats["calls"] == 3
        assert stats["min_usd"] < stats["median_usd"] < stats["max_usd"]
        assert stats["total_usd"] == pytest.approx(
            stats["min_usd"] + stats["median_usd"] + stats["max_usd"], rel=1e-3
        )

    def test_counts_a_blocked_call_too(self):
        from taxcite import cost as cost_module
        from taxcite.eval_harness import JudgeCostCap, judge_cost_stats

        # A blocked call was still billed, so leaving it out would understate
        # spend and pull the distribution toward the cheap end.
        cap = JudgeCostCap()
        blocking = MagicMock()
        blocking.evaluate.return_value = MagicMock(
            allowed=False, trip="rolling-median", observed=0.05, monthly_spend=1.0
        )
        original = cost_module.judge_cap
        cost_module.judge_cap = blocking
        try:
            with pytest.raises(cost_module.CostBudgetExceeded):
                cap.on_llm_end(
                    _judge_response(usage_metadata={"input_tokens": 5000, "output_tokens": 10})
                )
        finally:
            cost_module.judge_cap = original

        assert judge_cost_stats()["calls"] == 1


class TestJudgeJsonRepair:
    """The judge writes an escape JSON does not have, and retrying cannot help.

    On 2026-11-22 run 45066193925 lost one faithfulness question of fifty to
    `isn\\'t` inside a JSON string: legal in Python and JavaScript, illegal in
    JSON. temperature is 0, so ragas' three parse retries each received the
    identical invalid string, and 49/50 is publishable but not promotable.
    """

    def test_repairs_the_escape_that_actually_broke_a_run(self):
        import json

        from taxcite.eval_harness import repair_json_escapes

        broken = r'{"statements": [{"statement": "x", "reason": "income that isn\'t exempt", "verdict": 1}]}'
        with pytest.raises(json.JSONDecodeError):
            json.loads(broken)

        parsed = json.loads(repair_json_escapes(broken))
        assert parsed["statements"][0]["reason"] == "income that isn't exempt"

    def test_leaves_valid_json_exactly_as_it_was(self):
        from taxcite.eval_harness import repair_json_escapes

        good = '{"statements": [{"statement": "x", "verdict": 1}]}'
        assert repair_json_escapes(good) == good

    def test_leaves_prose_alone(self):
        from taxcite.eval_harness import repair_json_escapes

        prose = "I can\\'t answer that"
        assert repair_json_escapes(prose) == prose

    def test_returns_the_original_when_the_repair_does_not_help(self):
        # Otherwise a different parse failure comes back mangled, and the error
        # a reader sees is about text this function invented.
        from taxcite.eval_harness import repair_json_escapes

        truncated = r'{"statements": [{"reason": "isn\'t exempt"'
        assert repair_json_escapes(truncated) == truncated

    def test_does_not_corrupt_a_backslash_before_an_apostrophe(self):
        import json

        from taxcite.eval_harness import repair_json_escapes

        # An escaped backslash followed by a literal apostrophe is already
        # valid, and the naive substitution would leave \' behind and break it.
        # What protects this is the guard, not the pattern: the broken candidate
        # fails to parse, so the original comes back.
        valid = r'{"path": "C:\\", "note": "o\u0027k"}'
        json.loads(valid)
        assert repair_json_escapes(valid) == valid

        tricky = '{"a": "C:' + chr(92) + chr(92) + chr(39) + '"}'
        assert json.loads(tricky)["a"] == "C:" + chr(92) + chr(39)
        assert repair_json_escapes(tricky) == tricky

    def test_repairs_every_generation_the_judge_returns(self):
        # asyncio.run rather than pytest.mark.asyncio: this repo has no
        # pytest-asyncio and one test does not earn the dependency.
        import asyncio
        import json
        from types import SimpleNamespace

        from taxcite.eval_harness import _repair_generations

        gens = [[SimpleNamespace(text=r'{"reason": "isn\'t exempt"}')]]
        wrapper = SimpleNamespace()

        async def generate(*_args, **_kwargs):
            return SimpleNamespace(generations=gens)

        wrapper.generate = generate
        _repair_generations(wrapper)

        result = asyncio.run(wrapper.generate())
        assert json.loads(result.generations[0][0].text)["reason"] == "isn't exempt"


def test_judge_call_cost_walks_past_generations_that_carry_no_usage():
    from types import SimpleNamespace

    from taxcite import cost
    from taxcite.eval_harness import judge_call_cost

    # Ragas hands back a list of lists, and which entry carries usage_metadata
    # moves between langchain versions. The first list here has a generation
    # with none, so both loops have to keep going.
    bare = SimpleNamespace(message=SimpleNamespace(usage_metadata=None))
    priced = SimpleNamespace(
        message=SimpleNamespace(usage_metadata={"input_tokens": 1000, "output_tokens": 500})
    )
    # priced first in the second list, so the inner break is what stops the
    # loop. With priced last, a missing break would reach the same answer by
    # accident and the mutation would survive.
    response = SimpleNamespace(generations=[[bare], [priced, bare]], llm_output=None)

    expected = (
        1000 * cost.ANTHROPIC_INPUT_COST_PER_TOKEN + 500 * cost.ANTHROPIC_OUTPUT_COST_PER_TOKEN
    )
    assert judge_call_cost(response) == pytest.approx(expected)


def test_repair_json_escapes_leaves_invalid_json_with_nothing_to_repair():
    from taxcite.eval_harness import repair_json_escapes

    # Invalid, but not because of an illegal escape, so the substitution is a
    # no-op and the original has to come back untouched. Returning the
    # "repaired" string here would let this rewrite output it did not fix.
    broken = '{"verdict": }'
    assert repair_json_escapes(broken) == broken


def test_load_dataset_skips_blank_lines(tmp_path):
    from taxcite.eval_harness import _load_dataset

    path = tmp_path / "dataset.jsonl"
    path.write_text('{"question": "a"}\n\n   \n{"question": "b"}\n')

    # A trailing newline is normal in a hand-edited jsonl and json.loads("")
    # raises, so skipping blanks is what lets the file be edited by hand.
    assert [d["question"] for d in _load_dataset(path)] == ["a", "b"]


class _FakeSnapshot:
    def __init__(self, values, nxt=()):
        self.values = values
        self.next = nxt


class _FakeGraph:
    """Two calls, the same pair the server's /ask and /ask/resume use."""

    def __init__(self, snapshots):
        self._snapshots = list(snapshots)
        self.invocations = []

    def invoke(self, payload, config=None):
        self.invocations.append(payload)

    def get_state(self, config):
        return self._snapshots.pop(0)


def _chunk(text):
    from taxcite.chunk import Chunk

    return Chunk(pub_id="p936", ordinal=0, first_page=1, last_page=1, text=text)


def test_run_agent_auto_approves_the_human_review_interrupt():
    from langgraph.types import Command

    from taxcite.eval_harness import _run_agent_on_question

    paused = _FakeSnapshot({"answer": "", "chunks": []}, nxt=("human_review",))
    done = _FakeSnapshot({"answer": "Yes.", "chunks": [_chunk("Interest is deductible.")]})
    graph = _FakeGraph([paused, done])

    answer, contexts = _run_agent_on_question(graph, "Can I deduct?", {"configurable": {}})

    # Without the resume every question stops at the approval gate and the
    # whole eval scores empty answers, which reads as a model failure.
    assert answer == "Yes."
    assert contexts == ["Interest is deductible."]
    assert len(graph.invocations) == 2
    assert isinstance(graph.invocations[1], Command)


def test_run_agent_does_not_resume_a_graph_that_already_finished():
    from taxcite.eval_harness import _run_agent_on_question

    done = _FakeSnapshot({"answer": "No.", "chunks": []})
    graph = _FakeGraph([done])

    answer, contexts = _run_agent_on_question(graph, "Can I deduct?", {"configurable": {}})

    # A second invoke on a finished thread is a wasted generation call, and the
    # eval runs one per question across the dataset.
    assert (answer, contexts) == ("No.", [])
    assert len(graph.invocations) == 1


def _real_scores(data):
    """A real DataFrame, because _aggregate_metrics_for slices with .iloc."""
    import pandas as pd

    class _Scores:
        def to_pandas(self):
            return pd.DataFrame(data)

    return _Scores()


def test_aggregate_metrics_for_a_subset_of_rows():
    from taxcite.eval_harness import _aggregate_metrics_for

    scores = _real_scores(
        {
            "faithfulness": [1.0, 0.0, 1.0],
            "answer_relevancy": [0.9, 0.1, 0.5],
            "context_precision": [1.0, 0.0, 1.0],
        }
    )

    # Rows 0 and 2 only: the headline number keeps every question, and this is
    # the companion figure over the ones whose ground truth is not stale.
    assert _aggregate_metrics_for(scores, [0, 2]) == {
        "faithfulness": 1.0,
        "answer_relevancy": 0.7,
        "context_precision": 1.0,
    }


def test_aggregate_metrics_for_no_rows_is_empty_not_a_nan():
    from taxcite.eval_harness import _aggregate_metrics_for

    scores = _real_scores({"faithfulness": [1.0]})

    # Every question stale is possible after a TAX_YEAR bump. An empty mean is
    # NaN, which serialises to the invalid JSON literal NaN and makes the whole
    # report unparseable.
    assert _aggregate_metrics_for(scores, []) == {}


def test_provenance_records_the_revision_and_the_models():
    from taxcite.eval_harness import _provenance

    prov = _provenance()

    # A published score with no model version and no revision cannot be
    # compared against anything later.
    assert len(prov["git_revision"]) == 40
    assert isinstance(prov["git_dirty"], bool)
    assert prov["judge_embedding_model"] == "voyage-3"
    assert prov["corpus_embedding_model"] != prov["judge_embedding_model"]


def test_provenance_without_git_still_produces_a_report(monkeypatch):
    import subprocess

    from taxcite.eval_harness import _provenance

    def no_git(*args, **kwargs):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)

    prov = _provenance()

    # The image has no .git. Losing provenance is worth noting, not worth
    # failing a run that otherwise produced numbers.
    assert prov["git_revision"] is None
    assert prov["git_dirty"] is False
    assert prov["generated_at"]


def test_score_with_ragas_says_which_extra_to_install():
    from taxcite.eval_harness import _score_with_ragas

    # ragas and datasets live in the eval extra, and CI installs dev only. The
    # message is the whole value of catching ImportError here: the default is a
    # traceback three frames inside ragas.
    with pytest.raises(SystemExit, match=r"taxcite\[eval\]"):
        _score_with_ragas([{"user_input": "q", "response": "a"}])


@pytest.fixture
def stub_run_eval(monkeypatch, tmp_path):
    """Everything round run_eval, so it orchestrates against no network."""
    from taxcite import eval_harness as eh

    captured = {}

    monkeypatch.setattr("taxcite.agent.build_graph", lambda checkpointer=None: object())
    monkeypatch.setattr(
        eh, "_run_agent_on_question",
        lambda graph, question, config: captured["answers"][question],
    )

    def fake_score(records):
        captured["records"] = records
        # A real DataFrame: run_eval feeds this to both _aggregate_metrics and
        # _aggregate_metrics_for, and only the latter slices with .iloc, so the
        # hand-rolled frame above is enough for one of them and not the other.
        return _real_scores({"faithfulness": [1.0] * len(records)})

    monkeypatch.setattr(eh, "_score_with_ragas", fake_score)
    monkeypatch.setattr(
        eh, "_per_sample_metrics",
        lambda scores: [{"faithfulness": 1.0} for _ in captured["records"]],
    )
    monkeypatch.setattr(eh, "_provenance", lambda: {"git_revision": "deadbeef"})
    monkeypatch.setattr(eh, "judge_cost_stats", lambda: {"calls": 0, "usd": 0.0})
    return captured


def _dataset(tmp_path, items):
    import json as _json

    path = tmp_path / "dataset.jsonl"
    path.write_text("".join(_json.dumps(i) + "\n" for i in items))
    return path


def test_run_eval_uses_the_ragas_04_column_names(stub_run_eval, tmp_path):
    from taxcite.eval_harness import run_eval

    stub_run_eval["answers"] = {"Can I deduct?": ("Yes.", ["Interest is deductible."])}
    dataset = _dataset(tmp_path, [{"question": "Can I deduct?", "ground_truth": "Yes."}])

    run_eval(dataset_path=dataset, report_path=tmp_path / "report.json")

    # The old question/answer/contexts/ground_truth set still produces numbers,
    # which is the trap: context_precision needs `reference` and silently
    # scored against nothing under the old names, reporting 0.12 where the
    # retrieval was fine.
    assert set(stub_run_eval["records"][0]) == {
        "user_input",
        "response",
        "retrieved_contexts",
        "reference",
    }


def test_run_eval_sends_a_non_empty_context_list(stub_run_eval, tmp_path):
    from taxcite.eval_harness import run_eval

    stub_run_eval["answers"] = {"Unanswerable?": ("I do not know.", [])}
    dataset = _dataset(tmp_path, [{"question": "Unanswerable?", "ground_truth": "n/a"}])

    run_eval(dataset_path=dataset, report_path=tmp_path / "report.json")

    # Retrieval returning nothing is a real outcome, and ragas rejects an
    # empty list rather than scoring it zero.
    assert stub_run_eval["records"][0]["retrieved_contexts"] == [""]


def test_run_eval_flags_a_ground_truth_pinned_to_another_tax_year(
    stub_run_eval, tmp_path, monkeypatch
):
    from taxcite import eval_harness as eh

    monkeypatch.setattr(eh, "corpus_tax_year", lambda texts: "2024")
    stub_run_eval["answers"] = {
        "Old limit?": ("I cannot say for 2021.", ["2024 text"]),
        "Current limit?": ("$750,000.", ["2024 text"]),
    }
    dataset = _dataset(
        tmp_path,
        [
            {"question": "Old limit?", "ground_truth": "For 2021, the limit was X."},
            {"question": "Current limit?", "ground_truth": "The limit is $750,000."},
        ],
    )

    report = eh.run_eval(dataset_path=dataset, report_path=tmp_path / "report.json")

    # A correct refusal to state a year the ingested revision is not about
    # scores as a failure. Naming those keeps the headline honest without
    # letting the companion figure replace it.
    assert report["ground_truth_year_mismatch"] == ["Old limit?"]
    assert report["metrics_excluding_year_mismatch"] == {"faithfulness": 1.0}


def test_a_thin_run_does_not_overwrite_an_existing_report(stub_run_eval, tmp_path, monkeypatch):
    from taxcite import eval_harness as eh

    report_path = tmp_path / "report.json"
    report_path.write_text('{"metrics": "the good baseline"}')

    monkeypatch.setattr(
        eh, "_per_sample_metrics", lambda scores: [{"faithfulness": None}]
    )
    stub_run_eval["answers"] = {"Can I deduct?": ("Yes.", ["ctx"])}
    dataset = _dataset(tmp_path, [{"question": "Can I deduct?", "ground_truth": "Yes."}])

    with pytest.raises(ValueError, match="not publishable"):
        eh.run_eval(dataset_path=dataset, report_path=report_path)

    # check_coverage runs before the write for exactly this reason: a run whose
    # judges mostly did not answer must not replace a good baseline with its
    # own thin numbers.
    assert report_path.read_text() == '{"metrics": "the good baseline"}'


@pytest.fixture
def fake_judge_libs(monkeypatch):
    """Stand in for the eval extra's langchain packages.

    These tests can prove which callbacks and parsers *this* code attaches.
    They cannot prove langchain accepts those keyword arguments, because the
    real classes are not installed on a dev sync. The wiring is still worth
    pinning: without the JudgeCostCap callback the judge is unmetered, and the
    committed baseline's judge cost was $5.22 over 655 calls.
    """
    import sys
    import types

    built = {}

    class _ChatAnthropic:
        def __init__(self, **kwargs):
            built["chat"] = kwargs

    class _Embeddings:
        def __init__(self, **kwargs):
            built["embeddings"] = kwargs

    class _LLMWrapper:
        def __init__(self, **kwargs):
            built["wrapper"] = kwargs

    class _EmbWrapper:
        def __init__(self, inner):
            built["emb_wrapper"] = inner

    mods = {
        "langchain_anthropic": {"ChatAnthropic": _ChatAnthropic},
        "langchain_voyageai": {"VoyageAIEmbeddings": _Embeddings},
        "ragas.llms": {"LangchainLLMWrapper": _LLMWrapper},
        "ragas.embeddings": {"LangchainEmbeddingsWrapper": _EmbWrapper},
    }
    for name, attrs in mods.items():
        mod = types.ModuleType(name)
        for attr, value in attrs.items():
            setattr(mod, attr, value)
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setitem(sys.modules, "ragas", types.ModuleType("ragas"))
    return built


def test_the_judge_carries_the_cost_cap_and_the_finish_parser(fake_judge_libs, monkeypatch):
    from taxcite.eval_harness import JudgeCostCap, _judge_llm, judge_finished

    monkeypatch.setattr("taxcite.eval_harness._repair_generations", lambda w: w)
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

    _judge_llm()

    chat = fake_judge_libs["chat"]
    # temperature 0 is what makes a re-run comparable, and an unmetered judge
    # is the one cost in this project with no ceiling on it.
    assert chat["temperature"] == 0
    assert any(isinstance(cb, JudgeCostCap) for cb in chat["callbacks"])
    assert fake_judge_libs["wrapper"]["is_finished_parser"] is judge_finished


def test_the_judge_embeds_with_voyage_like_retrieval_does(fake_judge_libs):
    from taxcite.eval_harness import _judge_embeddings

    _judge_embeddings()

    # answer_relevancy embeds a generated question and compares it to the
    # original, so measuring distance with a different model than retrieval
    # uses would score a different geometry than the one being evaluated.
    assert fake_judge_libs["embeddings"] == {"model": "voyage-3"}


def test_score_with_ragas_passes_our_own_judge_and_embeddings(monkeypatch):
    import sys
    import types

    from taxcite import eval_harness as eh

    called = {}

    class _Dataset:
        @staticmethod
        def from_list(records):
            called["records"] = records
            return "dataset"

    def _evaluate(dataset, metrics, llm, embeddings):
        called.update(dataset=dataset, metrics=metrics, llm=llm, embeddings=embeddings)
        return "result"

    datasets_mod = types.ModuleType("datasets")
    datasets_mod.Dataset = _Dataset
    ragas_mod = types.ModuleType("ragas")
    ragas_mod.evaluate = _evaluate
    metrics_mod = types.ModuleType("ragas.metrics")
    for name in ("faithfulness", "answer_relevancy", "context_precision"):
        setattr(metrics_mod, name, f"metric:{name}")

    monkeypatch.setitem(sys.modules, "datasets", datasets_mod)
    monkeypatch.setitem(sys.modules, "ragas", ragas_mod)
    monkeypatch.setitem(sys.modules, "ragas.metrics", metrics_mod)
    monkeypatch.setattr(eh, "_judge_llm", lambda: "our-judge")
    monkeypatch.setattr(eh, "_judge_embeddings", lambda: "our-embeddings")

    assert eh._score_with_ragas([{"user_input": "q"}]) == "result"

    # Both have to be passed. Left unset, evaluate builds an OpenAI client and
    # fails on auth, which is a third provider this project neither configures
    # nor needs, and that failure is the whole reason they are explicit.
    assert called["llm"] == "our-judge"
    assert called["embeddings"] == "our-embeddings"
    assert called["metrics"] == [
        "metric:faithfulness",
        "metric:answer_relevancy",
        "metric:context_precision",
    ]
