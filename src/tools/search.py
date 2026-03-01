"""Web search tools with mock/live toggle via SEARCH_MODE env var."""

import os

import httpx
from langchain_core.tools import tool


@tool
def mock_search(query: str) -> str:
    """Search for information (returns fake results for offline development).

    Args:
        query: The search query string.

    Returns:
        Simulated search results as a string.
    """
    return (
        f"[mock] Results for '{query}':\n"
        "1. Example result A — a brief description of this fake result.\n"
        "2. Example result B — another placeholder result for offline testing.\n"
        "3. Example result C — a third simulated search result."
    )


@tool
def web_search(query: str) -> str:
    """Search the web for information using DuckDuckGo (no API key required).

    Respects the SEARCH_MODE environment variable: set to 'mock' to return
    fake results for offline development, or 'live' (default) to hit
    DuckDuckGo's instant-answer API.

    Args:
        query: The search query string.

    Returns:
        A string containing search results or an error message.
    """
    if os.getenv("SEARCH_MODE", "live").lower() == "mock":
        return mock_search.invoke(query)

    try:
        response = httpx.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_redirect": "1", "no_html": "1"},
            timeout=10.0,
        )
        response.raise_for_status()
        data = response.json()

        results: list[str] = []

        if data.get("AbstractText"):
            results.append(f"Summary: {data['AbstractText']}")

        for topic in data.get("RelatedTopics", [])[:5]:
            if isinstance(topic, dict) and topic.get("Text"):
                results.append(f"- {topic['Text']}")

        if not results:
            return f"No results found for '{query}'."

        return "\n".join(results)

    except httpx.HTTPError as exc:
        return f"Search request failed: {exc}"
