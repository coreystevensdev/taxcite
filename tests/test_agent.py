"""Unit tests for the LangGraph agent nodes and routing logic."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from taxcite.agent import (
    AgentState,
    _route_after_retrieve,
    _route_after_review,
    generate_answer,
    human_review,
    no_documents,
    rejected,
    retrieve,
)
from taxcite.chunk import Chunk

_FAKE_VEC = [0.0] * 1024
_FAKE_CHUNK = Chunk(
    pub_id="p17", ordinal=0, first_page=3, last_page=4, text="Interest is deductible."
)

_EMPTY_STATE: AgentState = {
    "question": "Can I deduct mortgage interest?",
    "chunks": [],
    "answer": "",
    "citations": [],
}


def _state_with_chunks() -> AgentState:
    return {**_EMPTY_STATE, "chunks": [_FAKE_CHUNK]}


# retrieve node


def test_retrieve_embeds_question_and_returns_chunks():
    mock_conn = MagicMock()
    with (
        patch("taxcite.agent.embed.embed_query", return_value=_FAKE_VEC) as mock_embed,
        patch("taxcite.agent.db.get_connection", return_value=mock_conn),
        patch("taxcite.agent.db.search_chunks", return_value=[_FAKE_CHUNK]) as mock_search,
    ):
        result = retrieve(_EMPTY_STATE)

    mock_embed.assert_called_once_with("Can I deduct mortgage interest?")
    # the wider candidate set, not the 8 the model ends up seeing: the reranker
    # needs something to choose between
    mock_search.assert_called_once_with(mock_conn, _FAKE_VEC, top_k=24)
    assert result["chunks"] == [_FAKE_CHUNK]
    mock_conn.close.assert_called_once()


def test_retrieve_narrows_candidates_through_the_reranker():
    mock_conn = MagicMock()
    candidates = [_FAKE_CHUNK] * 24
    reranked = [_FAKE_CHUNK] * 8
    with (
        patch("taxcite.agent.embed.embed_query", return_value=_FAKE_VEC),
        patch("taxcite.agent.db.get_connection", return_value=mock_conn),
        patch("taxcite.agent.db.search_chunks", return_value=candidates),
        patch("taxcite.agent.rerank.rerank", return_value=reranked) as mock_rerank,
    ):
        result = retrieve(_EMPTY_STATE)

    mock_rerank.assert_called_once_with("Can I deduct mortgage interest?", candidates, 8)
    assert result["chunks"] == reranked


def test_retrieve_closes_connection_on_search_error():
    mock_conn = MagicMock()
    with (
        patch("taxcite.agent.embed.embed_query", return_value=_FAKE_VEC),
        patch("taxcite.agent.db.get_connection", return_value=mock_conn),
        patch("taxcite.agent.db.search_chunks", side_effect=RuntimeError("db down")),
        pytest.raises(RuntimeError),
    ):
        retrieve(_EMPTY_STATE)

    mock_conn.close.assert_called_once()


# routing after retrieve


def test_route_returns_human_review_when_chunks_present():
    assert _route_after_retrieve(_state_with_chunks()) == "human_review"


def test_route_returns_no_documents_when_chunks_empty():
    assert _route_after_retrieve(_EMPTY_STATE) == "no_documents"


# routing after human_review


def test_route_after_review_approved():
    state = {**_state_with_chunks(), "human_approved": True}
    assert _route_after_review(state) == "generate_answer"


def test_route_after_review_rejected():
    state = {**_state_with_chunks(), "human_approved": False}
    assert _route_after_review(state) == "rejected"


def test_route_after_review_none_treated_as_rejected():
    # human_approved absent or None routes to rejected
    assert _route_after_review(_state_with_chunks()) == "rejected"


# human_review node


def test_human_review_approved_sets_state():
    with patch("taxcite.agent.interrupt", return_value=True):
        result = human_review(_state_with_chunks())
    assert result == {"human_approved": True}


def test_human_review_rejected_sets_state():
    with patch("taxcite.agent.interrupt", return_value=False):
        result = human_review(_state_with_chunks())
    assert result == {"human_approved": False}


def test_human_review_passes_chunks_preview_to_interrupt():
    with patch("taxcite.agent.interrupt", return_value=True) as mock_interrupt:
        human_review(_state_with_chunks())

    call_args = mock_interrupt.call_args[0][0]
    assert "chunks_preview" in call_args
    assert call_args["chunks_preview"][0]["pub_id"] == "p17"


# generate_answer node


def _make_tool_response(answer: str, citations: list[dict]) -> MagicMock:
    tool_block = SimpleNamespace(
        type="tool_use",
        name="submit_answer",
        input={"answer": answer, "citations": citations},
    )
    response = MagicMock()
    response.content = [tool_block]
    response.usage = SimpleNamespace(input_tokens=200, output_tokens=100)
    return response


def test_generate_answer_parses_tool_call():
    expected_answer = "Yes, mortgage interest is deductible [p17, pp.3-4]."
    expected_citations = [{"pub_id": "p17", "first_page": 3, "last_page": 4}]
    mock_response = _make_tool_response(expected_answer, expected_citations)

    with (
        patch("taxcite.agent.anthropic.Anthropic") as MockClient,
        patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
    ):
        MockClient.return_value.messages.create.return_value = mock_response
        result = generate_answer(_state_with_chunks())

    assert result["answer"] == expected_answer
    assert result["citations"] == expected_citations


def test_generate_answer_formats_multi_page_citation_correctly():
    """Verifies pp.X-Y format for multi-page chunks vs p.X for single-page."""
    two_page_chunk = Chunk(pub_id="p936", ordinal=1, first_page=5, last_page=6, text="text")
    state = {**_EMPTY_STATE, "chunks": [two_page_chunk]}

    mock_response = _make_tool_response("answer", [])
    with (
        patch("taxcite.agent.anthropic.Anthropic") as MockClient,
        patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
    ):
        mock_create = MockClient.return_value.messages.create
        mock_create.return_value = mock_response
        generate_answer(state)
        call_kwargs = mock_create.call_args
        user_content = call_kwargs[1]["messages"][0]["content"]

    assert "pp.5-6" in user_content


def test_generate_answer_raises_cost_budget_exceeded_when_cap_trips():
    from taxcite import cost
    from taxcite.cost import CostBudgetExceeded

    mock_response = _make_tool_response("answer", [])

    tripped = MagicMock()
    tripped.allowed = False
    tripped.trip = "monthly-budget"
    tripped.observed = 0.005
    tripped.monthly_spend = 10.01

    with (
        patch("taxcite.agent.anthropic.Anthropic") as MockClient,
        patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
        patch.object(cost.generation_cap, "evaluate", return_value=tripped),
    ):
        MockClient.return_value.messages.create.return_value = mock_response
        with pytest.raises(CostBudgetExceeded, match="monthly-budget"):
            generate_answer(_state_with_chunks())


# build_graph integration


def test_build_graph_compiles_without_checkpointer():
    from taxcite.agent import build_graph

    graph = build_graph()
    assert graph is not None


def test_build_graph_with_memory_checkpointer():
    from langgraph.checkpoint.memory import MemorySaver

    from taxcite.agent import build_graph

    graph = build_graph(checkpointer=MemorySaver())
    assert graph is not None


def test_build_graph_has_all_expected_nodes():
    from taxcite.agent import build_graph

    graph = build_graph()
    nodes = set(graph.get_graph().nodes.keys())
    expected = {"retrieve", "human_review", "generate_answer", "no_documents", "rejected"}
    assert expected.issubset(nodes)


# cost-cap pre-check in generate_answer


def test_generate_answer_pre_checks_budget_before_calling_llm():
    from taxcite import cost
    from taxcite.cost import CostBudgetExceeded

    blocked = MagicMock()
    blocked.allowed = False
    blocked.trip = "monthly-budget"

    with (
        patch("taxcite.agent.anthropic.Anthropic") as MockClient,
        patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
        patch.object(cost.generation_cap, "check", return_value=blocked),
    ):
        with pytest.raises(CostBudgetExceeded, match="pre-call"):
            generate_answer(_state_with_chunks())

        MockClient.return_value.messages.create.assert_not_called()


# no_documents node


def test_no_documents_returns_fallback_with_empty_citations():
    result = no_documents(_EMPTY_STATE)

    assert "No relevant" in result["answer"]
    assert result["citations"] == []


# rejected node


def test_rejected_returns_cancellation_message():
    result = rejected(_EMPTY_STATE)

    assert "cancelled" in result["answer"].lower()
    assert result["citations"] == []


def test_generate_answer_cites_a_single_page_without_a_range():
    single = Chunk(
        pub_id="p936", ordinal=0, first_page=7, last_page=7, text="Points are deductible."
    )
    captured = {}

    def capture(**kwargs):
        captured.update(kwargs)
        return _make_tool_response("Yes [p936, p.7].", [])

    with (
        patch("taxcite.agent.anthropic.Anthropic") as MockClient,
        patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
    ):
        MockClient.return_value.messages.create.side_effect = capture
        generate_answer({**_EMPTY_STATE, "chunks": [single]})

    # "pp.7-7" would be wrong in the prompt the model cites back from, and the
    # citation it returns is what the answer page links to.
    sent = captured["messages"][0]["content"]
    assert "p936, p.7:" in sent
    assert "pp.7-7" not in sent


def test_generate_answer_refuses_a_response_that_hit_max_tokens():
    from taxcite import cost

    response = _make_tool_response("A partial ans", [])
    response.stop_reason = "max_tokens"

    with (
        patch("taxcite.agent.anthropic.Anthropic") as MockClient,
        patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
        pytest.raises(cost.AnswerTruncated),
    ):
        MockClient.return_value.messages.create.return_value = response
        generate_answer(_state_with_chunks())


def test_generate_answer_refuses_tool_input_with_no_answer_key():
    from taxcite import cost

    truncated = SimpleNamespace(type="tool_use", name="submit_answer", input={"citations": []})
    response = MagicMock()
    response.content = [truncated]
    response.usage = SimpleNamespace(input_tokens=200, output_tokens=4096)
    response.stop_reason = "tool_use"

    with (
        patch("taxcite.agent.anthropic.Anthropic") as MockClient,
        patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
        pytest.raises(cost.AnswerTruncated) as exc,
    ):
        MockClient.return_value.messages.create.return_value = response
        generate_answer(_state_with_chunks())

    # This reached production twice as a bare KeyError from inside langgraph,
    # which is why the message names the payload.
    assert "submit_answer returned no answer" in str(exc.value)


def test_generate_answer_walks_past_a_text_block_to_the_tool_call():
    prose = SimpleNamespace(type="text", text="Let me check the publications.")
    tool = SimpleNamespace(
        type="tool_use", name="submit_answer", input={"answer": "Yes.", "citations": []}
    )
    response = MagicMock()
    response.content = [prose, tool]
    response.usage = SimpleNamespace(input_tokens=200, output_tokens=100)
    response.stop_reason = "tool_use"

    with (
        patch("taxcite.agent.anthropic.Anthropic") as MockClient,
        patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
    ):
        MockClient.return_value.messages.create.return_value = response
        result = generate_answer(_state_with_chunks())

    # Claude routinely emits prose before the tool call, so stopping at the
    # first block would read the answer as empty on an ordinary response.
    assert result["answer"] == "Yes."


def test_generate_answer_falls_back_to_text_when_no_tool_call_arrives():
    prose = SimpleNamespace(type="text", text="I could not determine that.")
    response = MagicMock()
    response.content = [prose]
    response.usage = SimpleNamespace(input_tokens=200, output_tokens=100)
    response.stop_reason = "end_turn"

    with (
        patch("taxcite.agent.anthropic.Anthropic") as MockClient,
        patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
    ):
        MockClient.return_value.messages.create.return_value = response
        result = generate_answer(_state_with_chunks())

    # tool_choice forces the call, so this should be unreachable in practice.
    # It is still the difference between an answer page and a 500.
    assert result == {"answer": "I could not determine that.", "citations": []}


def test_generate_answer_ignores_a_tool_call_that_is_not_submit_answer():
    other = SimpleNamespace(type="tool_use", name="search_more", input={"answer": "wrong"})
    submit = SimpleNamespace(
        type="tool_use", name="submit_answer", input={"answer": "right", "citations": []}
    )
    response = MagicMock()
    response.content = [other, submit]
    response.usage = SimpleNamespace(input_tokens=200, output_tokens=100)
    response.stop_reason = "tool_use"

    with (
        patch("taxcite.agent.anthropic.Anthropic") as MockClient,
        patch.dict("os.environ", {"ANTHROPIC_API_KEY": "test-key"}),
    ):
        MockClient.return_value.messages.create.return_value = response
        result = generate_answer(_state_with_chunks())

    # tool_choice forces submit_answer today, so this cannot happen yet. It
    # pins the contract for the day a second tool is added: only this tool's
    # input is the answer, whatever else the model reaches for.
    assert result["answer"] == "right"
