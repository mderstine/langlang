import json
import logging
import time
import uuid
from typing import Any, AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from src.api.schemas import ChatRequest, ChatResponse, HealthResponse, StreamChunk
from src.config import get_settings
from src.graph.builder import build_graph, get_default_graph, graph_to_mermaid
from src.tools.registry import get_tools_by_name, list_tools

router = APIRouter()
logger = logging.getLogger(__name__)

# Cache: frozenset(tool_names) | None -> compiled graph
_graph_cache: dict[frozenset | None, Any] = {}

_LC_ROLE_MAP = {
    "user": HumanMessage,
    "assistant": AIMessage,
    "system": SystemMessage,
}
_TYPE_TO_ROLE = {
    "HumanMessage": "user",
    "AIMessage": "assistant",
    "SystemMessage": "system",
    "ToolMessage": "tool",
}


def _to_lc_messages(messages: list[dict[str, str]]) -> list:
    return [_LC_ROLE_MAP.get(m["role"], HumanMessage)(content=m["content"]) for m in messages]


def _messages_to_dicts(messages: list) -> list[dict[str, Any]]:
    result = []
    for m in messages:
        role = _TYPE_TO_ROLE.get(type(m).__name__, "unknown")
        content = m.content if isinstance(m.content, str) else json.dumps(m.content)
        result.append({"role": role, "content": content})
    return result


def _get_graph(tools: list[str] | None = None):
    key: frozenset | None = frozenset(tools) if tools else None
    if key not in _graph_cache:
        if tools:
            tool_list = get_tools_by_name(tools)
            _graph_cache[key] = build_graph(tools=tool_list)
        else:
            _graph_cache[key] = get_default_graph()
    return _graph_cache[key]


def _provider_status(settings) -> dict[str, Any]:
    active = settings.llm_provider
    return {
        "ollama": {"configured": True, "active": active == "ollama", "url": settings.ollama_base_url},
        "groq": {"configured": bool(settings.groq_api_key), "active": active == "groq"},
        "anthropic": {"configured": bool(settings.anthropic_api_key), "active": active == "anthropic"},
        "openai": {"configured": bool(settings.openai_api_key), "active": active == "openai"},
        "gemini": {"configured": bool(settings.gemini_api_key), "active": active == "gemini"},
    }


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    settings = get_settings()
    uptime = time.time() - getattr(request.app.state, "start_time", time.time())
    return HealthResponse(
        status="ok",
        providers=_provider_status(settings),
        uptime=round(uptime, 2),
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    try:
        graph = _get_graph(req.tools)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    thread_id = req.thread_id or str(uuid.uuid4())
    lc_messages = _to_lc_messages(req.messages)
    config = {"configurable": {"thread_id": thread_id}}
    settings = get_settings()

    t0 = time.perf_counter()
    try:
        result = await graph.ainvoke({"messages": lc_messages}, config=config)
    except Exception as exc:
        logger.error("chat: graph error: %s", exc)
        raise HTTPException(status_code=500, detail=f"Graph execution error: {exc}")
    latency = time.perf_counter() - t0

    last = result["messages"][-1]
    response_text = last.content if isinstance(last.content, str) else json.dumps(last.content)

    tokens: dict[str, int] = {}
    if hasattr(last, "usage_metadata") and last.usage_metadata:
        um = last.usage_metadata
        tokens = {
            "input": um.get("input_tokens", 0),
            "output": um.get("output_tokens", 0),
            "total": um.get("total_tokens", 0),
        }

    metadata: dict[str, Any] = {
        "provider": settings.llm_provider,
        "model": settings.model_name,
        "latency": round(latency, 3),
        "tokens": tokens,
    }
    if req.provider_override and req.provider_override != settings.llm_provider:
        metadata["provider_override_warning"] = (
            f"Requested provider '{req.provider_override}' ignored; "
            f"using configured provider '{settings.llm_provider}'."
        )

    return ChatResponse(
        response=response_text,
        messages=_messages_to_dicts(result["messages"]),
        thread_id=thread_id,
        metadata=metadata,
    )


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest) -> StreamingResponse:
    try:
        graph = _get_graph(req.tools)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    thread_id = req.thread_id or str(uuid.uuid4())
    lc_messages = _to_lc_messages(req.messages)
    config = {"configurable": {"thread_id": thread_id}}
    settings = get_settings()

    async def _event_stream() -> AsyncIterator[str]:
        t0 = time.perf_counter()
        try:
            async for event in graph.astream_events(
                {"messages": lc_messages},
                config=config,
                version="v2",
            ):
                if event["event"] != "on_chat_model_stream":
                    continue
                content = event["data"]["chunk"].content
                if isinstance(content, str) and content:
                    yield f"data: {StreamChunk(delta=content, done=False).model_dump_json()}\n\n"
                elif isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and block.get("type") == "text":
                            text = block.get("text", "")
                            if text:
                                yield f"data: {StreamChunk(delta=text, done=False).model_dump_json()}\n\n"
        except Exception as exc:
            logger.error("stream: graph error: %s", exc)
            yield f"data: {StreamChunk(delta=f'[error] {exc}', done=True).model_dump_json()}\n\n"
            return

        latency = time.perf_counter() - t0
        yield f"data: {StreamChunk(delta='', done=True, metadata={'provider': settings.llm_provider, 'model': settings.model_name, 'latency': round(latency, 3), 'thread_id': thread_id}).model_dump_json()}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


@router.get("/graph/visualize")
async def graph_visualize() -> dict[str, str]:
    mermaid = graph_to_mermaid(get_default_graph())
    return {"mermaid": mermaid}


@router.get("/tools")
async def tools() -> dict[str, Any]:
    return {"tools": list_tools()}


@router.get("/config")
async def config() -> dict[str, Any]:
    s = get_settings()
    return {
        "llm_provider": s.llm_provider,
        "model_name": s.model_name,
        "llm_model": s.llm_model,
        "llm_temperature": s.llm_temperature,
        "llm_max_tokens": s.llm_max_tokens,
        "ollama_base_url": s.ollama_base_url,
        "ollama_model": s.ollama_model,
        "groq_model": s.groq_model,
        "anthropic_model": s.anthropic_model,
        "openai_model": s.openai_model,
        "gemini_model": s.gemini_model,
        "api_host": s.api_host,
        "api_port": s.api_port,
    }
