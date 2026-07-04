# Jarvis

A local-first personal AI assistant. Everything runs on this Mac — the model
(via Ollama), the tools, and eventually the memory. No cloud required.

## Setup

```sh
ollama serve                 # if not already running
ollama pull qwen3:30b-instruct   # the daily-driver model (~19 GB)
uv sync
uv run jarvis
```

One-shot mode for scripting and testing:

```sh
uv run jarvis -c "what time is it?"
uv run jarvis -m qwen3:4b -c "hi"     # override the model
```

Configuration lives in [config.toml](config.toml) — model, assistant name,
thinking mode, tool-step limit.

macOS will show one-time automation permission prompts the first time a tool
touches an app (e.g. Apple Music).

**Context window:** Ollama defaults to a small context. Once memory and more
tools land, run the server with a bigger one:

```sh
OLLAMA_CONTEXT_LENGTH=16384 ollama serve
```

## Architecture

```
CLI (cli.py)  →  Agent loop (agent.py)  →  LLM wrapper (llm.py)  →  Ollama
                      ↓
                Tool registry (tools/)
```

- `llm.py` is the only file that knows about Ollama. Swapping backends
  (MLX, llama.cpp, a cloud router) touches nothing else.
- Tools are plain functions with an `@tool` decorator — type hints become the
  JSON schema, the docstring is what the model reads. Anything that acts on
  the outside world (send, delete, post) registers with
  `requires_confirmation=True` and the CLI asks first.
- The agent loop is deliberately homegrown (~100 lines): model streams a
  response, tool calls execute, results feed back, repeat until it answers
  in plain text or hits `max_steps`.

## Roadmap

- [x] Phase 0 — agent loop, tool registry, CLI chat, starter tools (time, Apple Music)
- [x] Phase 1 — real tools: Calendar (EventKit), notes (markdown folder), web search (DuckDuckGo)
- [ ] Phase 2 — memory: SQLite + vector index (`nomic-embed-text`), fact extraction, retrieval into context; MCP client support
- [ ] Phase 3 — proactive: scheduler, morning news + arXiv digest scored by interest profile, email drafting (Gmail API)
- [ ] Phase 4 — voice: openWakeWord → whisper.cpp → agent → Kokoro TTS, streaming end to end
- [ ] Phase 5 — self-evolution: nightly reflection job, digest feedback loop, trip-planner agent
