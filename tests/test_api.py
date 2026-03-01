from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from src.api.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "providers" in body
    assert "uptime" in body


def test_tools():
    resp = client.get("/tools")
    assert resp.status_code == 200
    assert "tools" in resp.json()


def test_config():
    resp = client.get("/config")
    assert resp.status_code == 200
    body = resp.json()
    assert "llm_provider" in body
    assert "model_name" in body
    # API keys must not be present
    for key in ("anthropic_api_key", "openai_api_key", "groq_api_key", "gemini_api_key"):
        assert key not in body


def test_graph_visualize():
    resp = client.get("/graph/visualize")
    assert resp.status_code == 200
    assert "mermaid" in resp.json()


@patch("src.api.routes._get_graph")
def test_chat_endpoint(mock_get_graph):
    mock_graph = MagicMock()
    ai_reply = AIMessage(content="4")
    mock_graph.ainvoke = AsyncMock(return_value={"messages": [ai_reply]})
    mock_get_graph.return_value = mock_graph

    resp = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "What is 2+2?"}]},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["response"] == "4"
    assert "thread_id" in data
    assert "metadata" in data
    assert "provider" in data["metadata"]
    assert "latency" in data["metadata"]


@patch("src.api.routes._get_graph")
def test_chat_invalid_tools(mock_get_graph):
    mock_get_graph.side_effect = KeyError("Unknown tool(s): ['fake_tool']")
    resp = client.post(
        "/chat",
        json={"messages": [{"role": "user", "content": "hi"}], "tools": ["fake_tool"]},
    )
    assert resp.status_code == 400
