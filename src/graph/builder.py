"""Graph compilation."""

import logging

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from src.graph.edges import should_continue
from src.graph.nodes import summarize_node
from src.graph.state import AgentState
from src.llm_router import get_llm

logger = logging.getLogger(__name__)


def build_graph(tools: list[BaseTool] | None = None):
    """Compile a LangGraph StateGraph with the given tools.

    Args:
        tools: Tools to bind to the agent. Defaults to the registry tools.

    Returns:
        A compiled LangGraph graph with a MemorySaver checkpointer.
    """
    from src.tools.registry import get_tools as _get_tools

    effective_tools: list[BaseTool] = tools if tools is not None else _get_tools()
    tool_map: dict[str, BaseTool] = {t.name: t for t in effective_tools}

    def _agent(state: AgentState) -> dict:
        iteration = state.get("iteration_count", 0) + 1  # type: ignore[misc]
        logger.info("agent: iteration %d", iteration)
        try:
            response: AIMessage = get_llm().bind_tools(effective_tools).invoke(state["messages"])
        except Exception as exc:
            logger.error("agent: LLM error: %s", exc)
            response = AIMessage(content=f"[agent error] {exc}")
        return {"messages": [response], "iteration_count": iteration}

    def _tool(state: AgentState) -> dict:
        logger.info("tool: executing tool calls")
        last = state["messages"][-1]
        tool_msgs: list[ToolMessage] = []
        last_name: str | None = None
        last_out: str | None = None
        for tc in last.tool_calls:
            name = tc["name"]
            t = tool_map.get(name)
            try:
                result = t.invoke(tc["args"]) if t else f"Tool '{name}' not found."
            except Exception as exc:
                result = f"Tool '{name}' raised: {exc}"
                logger.error("tool: '%s' error: %s", name, exc)
            last_name, last_out = name, str(result)
            tool_msgs.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
        return {"messages": tool_msgs, "current_tool": last_name, "tool_output": last_out}

    graph = StateGraph(AgentState)
    graph.add_node("agent", _agent)
    graph.add_node("tool", _tool)
    graph.add_node("summarize", summarize_node)

    graph.set_entry_point("agent")

    graph.add_conditional_edges(
        "agent",
        should_continue,
        {"tool": "tool", "summarize": "summarize", "__end__": END},
    )
    graph.add_edge("tool", "agent")
    graph.add_edge("summarize", END)

    return graph.compile(checkpointer=MemorySaver())


_default_graph = None


def get_default_graph():
    """Return a singleton compiled graph using the default tool registry."""
    global _default_graph
    if _default_graph is None:
        _default_graph = build_graph()
    return _default_graph


def graph_to_mermaid(graph) -> str:
    """Return a Mermaid diagram string for the given compiled graph."""
    return graph.get_graph().draw_mermaid()
