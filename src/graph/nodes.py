"""Agent node functions for the LangGraph graph."""

import logging

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.graph.state import AgentState
from src.llm_router import get_llm
from src.tools.registry import get_tool_map, get_tools

logger = logging.getLogger(__name__)


def agent_node(state: AgentState) -> dict:
    """Primary LLM node — calls the configured provider with tools bound."""
    iteration = state.get("iteration_count", 0) + 1  # type: ignore[misc]
    logger.info("agent_node: iteration %d", iteration)
    try:
        llm = get_llm()
        llm_with_tools = llm.bind_tools(get_tools())
        response: AIMessage = llm_with_tools.invoke(state["messages"])
    except Exception as exc:
        logger.error("agent_node: LLM error: %s", exc)
        response = AIMessage(content=f"[agent error] {exc}")
    return {"messages": [response], "iteration_count": iteration}


def tool_node(state: AgentState) -> dict:
    """Execute tool calls embedded in the last AI message."""
    logger.info("tool_node: executing tool calls")
    last_message = state["messages"][-1]
    tool_map = get_tool_map()
    tool_messages: list[ToolMessage] = []
    last_tool_name: str | None = None
    last_tool_output: str | None = None

    for tool_call in last_message.tool_calls:
        name = tool_call["name"]
        logger.info("tool_node: running '%s'", name)
        tool = tool_map.get(name)
        try:
            if tool is None:
                result = f"Tool '{name}' not found."
                logger.warning("tool_node: unknown tool '%s'", name)
            else:
                result = tool.invoke(tool_call["args"])
        except Exception as exc:
            result = f"Tool '{name}' raised an error: {exc}"
            logger.error("tool_node: '%s' error: %s", name, exc)

        last_tool_name = name
        last_tool_output = str(result)
        tool_messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

    return {
        "messages": tool_messages,
        "current_tool": last_tool_name,
        "tool_output": last_tool_output,
    }


def summarize_node(state: AgentState) -> dict:
    """Condense conversation history into a final answer using the LLM."""
    logger.info("summarize_node: generating final summary")
    try:
        llm = get_llm()
        prompt = [
            *state["messages"],
            HumanMessage(content="Please summarize the conversation and provide a final answer."),
        ]
        response: AIMessage = llm.invoke(prompt)
        return {"messages": [response], "final_answer": response.content}
    except Exception as exc:
        logger.error("summarize_node: error: %s", exc)
        return {"final_answer": f"[summary error] {exc}"}


def human_input_node(state: AgentState) -> dict:
    """Placeholder for human-in-the-loop; returns state unchanged."""
    logger.info("human_input_node: awaiting human input (placeholder)")
    return {}
