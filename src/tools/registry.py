"""Tool registration and lookup."""

from langchain_core.tools import BaseTool

from src.tools.calculator import add, divide, multiply
from src.tools.search import web_search

_REGISTRY: dict[str, BaseTool] = {
    t.name: t for t in [add, multiply, divide, web_search]
}


def get_default_tools() -> list[BaseTool]:
    """Return all registered tools."""
    return list(_REGISTRY.values())


def get_tools_by_name(names: list[str]) -> list[BaseTool]:
    """Return specific tools by name.

    Args:
        names: Tool names to retrieve.

    Raises:
        KeyError: If a requested tool name is not registered.
    """
    missing = [n for n in names if n not in _REGISTRY]
    if missing:
        raise KeyError(f"Unknown tool(s): {missing}. Available: {list(_REGISTRY)}")
    return [_REGISTRY[n] for n in names]


def register_tool(tool: BaseTool) -> None:
    """Register a tool at runtime, overwriting any existing tool with the same name.

    Args:
        tool: A LangChain BaseTool instance to register.
    """
    _REGISTRY[tool.name] = tool


def list_tools() -> list[dict[str, str]]:
    """Return the name and description of every registered tool.

    Returns:
        List of dicts with 'name' and 'description' keys.
    """
    return [{"name": t.name, "description": t.description} for t in _REGISTRY.values()]


# ---------------------------------------------------------------------------
# Backward-compatible aliases used by src/graph/nodes.py and tests
# ---------------------------------------------------------------------------

def get_tools() -> list[BaseTool]:
    return get_default_tools()


def get_tool_map() -> dict[str, BaseTool]:
    return dict(_REGISTRY)
