#!/usr/bin/env python
"""Connectivity check for all LLM providers that have API keys configured.

Run from the project root:
    uv run python scripts/test_providers.py
    # or
    python -m scripts.test_providers
"""

import os
import sys

# Allow running as `python scripts/test_providers.py` from the project root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Settings, get_settings
from src.llm_router import test_connection

# (provider, cheap/fast model for probing — avoids burning quota on large models)
_PROBE_MODELS: list[tuple[str, str]] = [
    ("anthropic", "claude-haiku-4-5-20251001"),
    ("gemini", "gemini-2.0-flash"),
    ("groq", "llama-3.1-8b-instant"),
    ("openai", "gpt-4o-mini"),
    ("ollama", "llama3.2"),
]


def _is_configured(provider: str, settings: Settings) -> bool:
    """Return True when the provider can be used (local or API key present)."""
    if provider == "ollama":
        return True
    return bool(getattr(settings, f"{provider}_api_key", ""))


def _print_table(rows: list[dict]) -> None:
    W = {"provider": 11, "model": 30, "status": 6, "latency": 12}
    sep = "-" * (sum(W.values()) + len(W) * 2)
    header = (
        f"{'PROVIDER':<{W['provider']}}"
        f"  {'MODEL':<{W['model']}}"
        f"  {'STATUS':<{W['status']}}"
        f"  {'LATENCY':>{W['latency']}}"
    )
    print(f"\n{sep}\n{header}\n{sep}")
    for r in rows:
        status = "OK" if r["success"] else "FAIL"
        latency = f"{r['latency_ms']} ms" if r["latency_ms"] is not None else "—"
        print(
            f"{r['provider']:<{W['provider']}}"
            f"  {r['model']:<{W['model']}}"
            f"  {status:<{W['status']}}"
            f"  {latency:>{W['latency']}}"
        )
        if r["error"]:
            print(f"  error: {r['error']}")
    print(sep + "\n")


def main() -> None:
    settings = get_settings()
    candidates = [(p, m) for p, m in _PROBE_MODELS if _is_configured(p, settings)]

    if not candidates:
        print("No providers configured. Set at least one API key in .env.")
        return

    print(f"Probing {len(candidates)} provider(s)…")
    rows: list[dict] = []
    for provider, model in candidates:
        print(f"  {provider}/{model} …", end=" ", flush=True)
        result = test_connection(provider=provider, model=model)
        tag = "OK" if result["success"] else f"FAIL ({result['error']})"
        print(tag)
        rows.append(result)

    _print_table(rows)


if __name__ == "__main__":
    main()
