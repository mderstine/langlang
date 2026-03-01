"""LangFlow custom component for the langlang LangGraph backend.

Installation
------------
Point LangFlow at this directory via the LANGFLOW_COMPONENTS_PATH env var:

    export LANGFLOW_COMPONENTS_PATH=/path/to/langlang/langflow_components
    langflow run

Or drop this file into ~/.langflow/custom_components/ directly.

Requires:
    pip install httpx langflow
"""

import uuid

import httpx
from langflow.custom import Component
from langflow.inputs import MessageTextInput, StrInput
from langflow.io import Output
from langflow.schema.message import Message


class LangGraphConnector(Component):
    """Send messages to a langlang LangGraph backend and return the AI response."""

    display_name = "LangGraph Connector"
    description = (
        "Connects to a langlang LangGraph backend (POST /chat). "
        "Supports conversation memory via thread_id, optional tool selection, "
        "and provider override."
    )
    icon = "LangChain"
    name = "LangGraphConnector"

    inputs = [
        MessageTextInput(
            name="input_value",
            display_name="Message",
            info="The user message to send to the LangGraph backend.",
            required=True,
        ),
        StrInput(
            name="api_url",
            display_name="API URL",
            value="http://localhost:8000",
            info="Base URL of the langlang FastAPI server.",
            required=True,
        ),
        StrInput(
            name="thread_id",
            display_name="Thread ID",
            value="",
            info=(
                "Conversation thread ID for cross-turn memory. "
                "Leave blank to auto-generate a new thread per component instance."
            ),
        ),
        StrInput(
            name="tools",
            display_name="Tools",
            value="",
            info=(
                "Comma-separated tool names to enable "
                "(e.g. add,multiply,web_search). "
                "Leave blank to use all registered tools."
            ),
            advanced=True,
        ),
        StrInput(
            name="provider_override",
            display_name="Provider Override",
            value="",
            info=(
                "Override the backend LLM provider "
                "(ollama / groq / anthropic / openai). "
                "Leave blank to use the server's configured default."
            ),
            advanced=True,
        ),
    ]

    outputs = [
        Output(
            display_name="Response",
            name="message",
            method="chat",
        ),
    ]

    # ------------------------------------------------------------------
    # Public output method
    # ------------------------------------------------------------------

    def chat(self) -> Message:
        """POST the user message to /chat and return the backend response."""
        thread_id = self._resolve_thread_id()
        payload = self._build_payload(thread_id)
        data = self._post_chat(payload)

        resolved_thread = data.get("thread_id", thread_id)
        self.status = f"thread_id: {resolved_thread}"

        metadata = data.get("metadata", {})
        return Message(
            text=data.get("response", ""),
            sender="Machine",
            sender_name=metadata.get("model", "LangGraph"),
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _resolve_thread_id(self) -> str:
        explicit = (self.thread_id or "").strip()
        if explicit:
            return explicit
        # Stable auto-generated ID that persists for the lifetime of this
        # component instance (i.e. one LangFlow session/run).
        if not hasattr(self, "_auto_thread_id"):
            self._auto_thread_id = str(uuid.uuid4())
        return self._auto_thread_id  # type: ignore[attr-defined]

    def _build_payload(self, thread_id: str) -> dict:
        tools: list[str] | None = None
        if (self.tools or "").strip():
            tools = [t.strip() for t in self.tools.split(",") if t.strip()]

        provider_override: str | None = (self.provider_override or "").strip() or None

        return {
            "messages": [{"role": "user", "content": str(self.input_value)}],
            "thread_id": thread_id,
            "tools": tools,
            "provider_override": provider_override,
        }

    def _post_chat(self, payload: dict) -> dict:
        url = self.api_url.rstrip("/") + "/chat"
        try:
            with httpx.Client(timeout=120.0) as client:
                response = client.post(url, json=payload)
                response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise ValueError(
                f"LangGraph backend returned HTTP {exc.response.status_code}: "
                f"{exc.response.text}"
            ) from exc
        except httpx.RequestError as exc:
            raise ValueError(
                f"Could not reach LangGraph backend at {url}: {exc}"
            ) from exc
        return response.json()
