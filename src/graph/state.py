from typing import Annotated
from langgraph.graph.message import add_messages
from typing_extensions import NotRequired, TypedDict


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    current_tool: NotRequired[str | None]
    tool_output: NotRequired[str | None]
    iteration_count: NotRequired[int]
    max_iterations: NotRequired[int]  # default 10, enforced in agent_node
    final_answer: NotRequired[str | None]
