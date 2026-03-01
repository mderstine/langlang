"""Conditional routing logic for the agent graph."""

import logging

from src.graph.state import AgentState

logger = logging.getLogger(__name__)

_DEFAULT_MAX_ITERATIONS = 10


def should_continue(state: AgentState) -> str:
    """Route to tool execution, summarize on iteration limit, or END."""
    iteration_count = state.get("iteration_count", 0)  # type: ignore[misc]
    max_iterations = state.get("max_iterations", _DEFAULT_MAX_ITERATIONS)  # type: ignore[misc]

    if iteration_count >= max_iterations:
        logger.warning(
            "should_continue: max iterations (%d) reached, routing to summarize",
            max_iterations,
        )
        return "summarize"

    last_message = state["messages"][-1]
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "tool"

    return "__end__"


def route_tool_output(state: AgentState) -> str:  # noqa: ARG001
    """After tool execution, always route back to the agent node."""
    return "agent"
