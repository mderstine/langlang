from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    messages: list[dict[str, str]] = Field(..., description="Conversation messages [{role, content}]")
    thread_id: str | None = Field(None, description="Thread ID for conversation continuity")
    provider_override: str | None = Field(None, description="Override the default LLM provider")
    tools: list[str] | None = Field(None, description="Specific tool names to enable (None = all)")


class ChatResponse(BaseModel):
    response: str
    messages: list[dict[str, Any]]
    thread_id: str
    metadata: dict[str, Any]


class StreamChunk(BaseModel):
    delta: str
    done: bool
    metadata: dict[str, Any] | None = None


class HealthResponse(BaseModel):
    status: str = "ok"
    providers: dict[str, Any] = Field(default_factory=dict)
    uptime: float = 0.0
