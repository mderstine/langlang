#!/usr/bin/env python
"""CLI runner for interactively testing the agent graph."""

import asyncio
import sys
from langchain_core.messages import HumanMessage
from src.graph.builder import build_graph
from src.config import get_settings


async def main():
    settings = get_settings()
    graph = build_graph()

    print(f"langlang CLI — provider={settings.default_provider} model={settings.default_model}")
    print("Type your message and press Enter. Ctrl-C to quit.\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue

        result = await graph.ainvoke(
            {
                "messages": [HumanMessage(content=user_input)],
                "provider": settings.default_provider,
                "model": settings.default_model,
            }
        )
        reply = result["messages"][-1].content
        print(f"Agent: {reply}\n")


if __name__ == "__main__":
    asyncio.run(main())
