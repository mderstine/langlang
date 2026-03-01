import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from langchain_core.messages import HumanMessage, AIMessage
from src.graph.edges import should_continue
from src.graph.state import AgentState


def _make_state(messages) -> AgentState:
    return AgentState(messages=messages, provider="anthropic", model="claude-sonnet-4-6")


def test_should_continue_with_tool_calls():
    msg = MagicMock(spec=AIMessage)
    msg.tool_calls = [{"id": "1", "name": "calculator", "args": {"expression": "2+2"}}]
    state = _make_state([HumanMessage(content="hi"), msg])
    assert should_continue(state) == "tool"


def test_should_continue_without_tool_calls():
    msg = MagicMock(spec=AIMessage)
    msg.tool_calls = []
    state = _make_state([HumanMessage(content="hi"), msg])
    assert should_continue(state) == "__end__"


def test_graph_compiles():
    from src.graph.builder import build_graph
    graph = build_graph()
    assert graph is not None
