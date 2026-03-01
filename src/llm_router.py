"""Multi-LLM provider factory with singleton caching, tool binding, and connectivity testing.

Usage:
    from src.llm_router import get_llm, get_llm_with_tools, test_connection

    llm = get_llm()                                    # uses .env defaults
    llm = get_llm(provider="groq", model="llama3-8b")  # explicit override (A/B testing)
    llm = get_llm_with_tools(tools=[my_tool])          # with bound tools
    result = test_connection(provider="anthropic")     # {"success": True, "latency_ms": 312.4, ...}
"""

import time
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage

from src.config import Settings, get_settings

_SUPPORTED_PROVIDERS = ("anthropic", "gemini", "groq", "ollama", "openai")

# Singleton cache: (provider, model, temperature, max_tokens) -> LLM instance.
# Calls that pass extra kwargs bypass the cache so they get a freshly-configured instance.
_llm_cache: dict[tuple, BaseChatModel] = {}


def _build_llm(
    provider: str,
    model: str,
    temperature: float,
    max_tokens: int,
    settings: Settings,
    **kwargs: Any,
) -> BaseChatModel:
    """Instantiate the ChatModel for the given provider. Not called directly by callers."""
    if provider == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. Add it to your .env file."
            )
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=model,
            api_key=settings.anthropic_api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

    if provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not set. Add it to your .env file.")
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=model,
            api_key=settings.groq_api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model,
            base_url=settings.ollama_base_url,
            temperature=temperature,
            num_predict=max_tokens,
            **kwargs,
        )

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model,
            api_key=settings.openai_api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs,
        )

    if provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set. Add it to your .env file.")
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model,
            google_api_key=settings.gemini_api_key,
            temperature=temperature,
            max_output_tokens=max_tokens,
            **kwargs,
        )

    raise ValueError(f"Unknown provider {provider!r}. Supported: {_SUPPORTED_PROVIDERS}")


def get_llm(
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    **kwargs: Any,
) -> BaseChatModel:
    """Return a ChatModel instance, reusing a cached singleton when possible.

    Parameters override .env defaults, enabling A/B testing across providers at
    runtime without restarting the server.  The same (provider, model,
    temperature, max_tokens) tuple always returns the same object.  Extra keyword
    arguments bypass the cache so callers receive a freshly-configured instance.
    """
    settings: Settings = get_settings()
    provider = provider or settings.llm_provider
    model = model or settings.model_name
    temperature = temperature if temperature is not None else settings.llm_temperature
    max_tokens = max_tokens if max_tokens is not None else settings.llm_max_tokens

    cache_key = (provider, model, temperature, max_tokens)
    if not kwargs and cache_key in _llm_cache:
        return _llm_cache[cache_key]

    llm = _build_llm(provider, model, temperature, max_tokens, settings, **kwargs)

    if not kwargs:
        _llm_cache[cache_key] = llm

    return llm


def get_llm_with_tools(
    tools: list,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> BaseChatModel:
    """Return a ChatModel with tools bound for function/tool calling.

    Retrieves (or creates) the singleton LLM and calls .bind_tools() on it.
    The bound model is returned as a new object; the base singleton is unchanged.
    """
    llm = get_llm(provider=provider, model=model, temperature=temperature, max_tokens=max_tokens)
    return llm.bind_tools(tools)


def test_connection(
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Send a minimal probe message and return a connectivity result dict.

    Returns:
        {
            "provider": str,
            "model": str,
            "success": bool,
            "latency_ms": float | None,   # wall-clock ms for the round-trip
            "error": str | None,
        }
    """
    settings: Settings = get_settings()
    provider = provider or settings.llm_provider
    # Resolve model independently: if the caller didn't pass one and llm_model is
    # empty, fall back to the provider-specific default rather than settings.model_name
    # (which reflects the *active* provider, not the one being tested).
    if model is None:
        model = {
            "anthropic": settings.anthropic_model,
            "gemini": settings.gemini_model,
            "groq": settings.groq_model,
            "ollama": settings.ollama_model,
            "openai": settings.openai_model,
        }.get(provider, settings.model_name)

    result: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "success": False,
        "latency_ms": None,
        "error": None,
    }

    try:
        llm = get_llm(provider=provider, model=model)
        t0 = time.perf_counter()
        llm.invoke([HumanMessage(content="Hello")])
        result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        result["success"] = True
    except Exception as exc:
        result["error"] = str(exc)

    return result
