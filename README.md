# langlang

Multi-LLM agentic framework powered by LangGraph. Routes requests across Anthropic, Groq, and Ollama providers with a FastAPI serving layer.

## Quickstart

```bash
cp .env.example .env
# Fill in your API keys
make install
make run-api
```

## Make targets

| Target | Description |
|---|---|
| `make install` | Install dependencies with uv |
| `make dev` | Install dev dependencies |
| `make test` | Run test suite |
| `make run-api` | Start FastAPI server |
| `make run-graph` | Run graph via CLI |
| `make check-providers` | Test LLM provider connectivity |

## Project layout

```
src/
  config.py        # Pydantic settings
  llm_router.py    # Multi-provider LLM factory
  graph/           # LangGraph agent graph
  tools/           # Registered agent tools
  api/             # FastAPI application
scripts/
  run_graph.py     # CLI runner
  test_providers.py
```

## Providers

- **Anthropic** — Claude models via `langchain-anthropic`
- **Groq** — Fast inference via `langchain-groq`
- **Ollama** — Local models via `langchain-ollama`
