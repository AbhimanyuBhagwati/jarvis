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
                      ↓                ↘
                Tool registry (tools/)   Memory (memory.py, SQLite + vectors)
```

Memory: every turn is logged; relevant facts are recalled by embedding
similarity and injected into context; at session end the model distills the
user's own messages (never its own replies — fabrication laundering is real)
into durable facts, deduplicated by cosine similarity. `~/.jarvis/memory.db`.

- `llm.py` is the only file that knows about Ollama. Swapping backends
  (MLX, llama.cpp, a cloud router) touches nothing else.
- Tools are plain functions with an `@tool` decorator — type hints become the
  JSON schema, the docstring is what the model reads. Anything that acts on
  the outside world (send, delete, post) registers with
  `requires_confirmation=True` and the CLI asks first.
- The agent loop is deliberately homegrown (~100 lines): model streams a
  response, tool calls execute, results feed back, repeat until it answers
  in plain text or hits `max_steps`.
- External MCP servers declared under `[mcp_servers.<name>]` in config.toml
  are mounted at startup (`mcp_client.py`): their tools join the same
  registry, prefixed with the server name. Server stderr goes to
  `~/.jarvis/mcp/<name>.log`.

## Roadmap

- [x] Phase 0 — agent loop, tool registry, CLI chat, starter tools (time, Apple Music)
- [x] Phase 1 — real tools: Calendar (EventKit), notes (markdown folder), web search (DuckDuckGo)
- [x] Phase 2 — memory: episodic log + fact extraction into SQLite, vector recall (`nomic-embed-text`) injected each turn, remember/recall/forget tools
- [x] Phase 2.5 — MCP client: mount external MCP servers as native tools (`[mcp_servers.*]` in config; fetch mounted by default)
- [x] Phase 3 — proactive: `jarvis digest` (arXiv + RSS scored against interests + memory facts, composed into a dated note) and `jarvis schedule` (launchd job, daily at `digest_hour`; requires Ollama running at login)
- [x] Phase 5 (core, pulled forward) — self-evolution: nightly `jarvis reflect` consolidates facts (archive-first, size-change guard) and distills a persona briefing injected into every session's system prompt
- [ ] Phase 3.5 — email drafting (Gmail via MCP), digest feedback loop (thumbs up/down adjusts interests)
- [ ] Phase 4 — voice: openWakeWord → whisper.cpp → agent → Kokoro TTS, streaming end to end
- [ ] Phase 5b — trip-planner agent, LoRA fine-tuning on accumulated preferences (MLX)
