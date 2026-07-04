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

## Gmail setup (one-time)

Jarvis talks to Gmail through the [Gmail AutoAuth MCP server](https://github.com/GongRzhe/Gmail-MCP-Server).
Google requires a personal OAuth app — five minutes of console clicking:

1. [console.cloud.google.com](https://console.cloud.google.com) → create a
   project (name it anything, e.g. `jarvis`).
2. APIs & Services → Library → search **Gmail API** → Enable.
3. Google Auth Platform (OAuth consent screen) → External → fill in the app
   name + your email → add yourself as a **test user**.
4. Credentials → Create credentials → **OAuth client ID** → application type
   **Desktop app** → Download JSON.
5. `mkdir -p ~/.gmail-mcp && mv ~/Downloads/client_secret*.json ~/.gmail-mcp/gcp-oauth.keys.json`
6. `npx @gongrzhe/server-gmail-autoauth-mcp auth` — a browser opens; pick your
   account and allow. The token lands in `~/.gmail-mcp/credentials.json`.
7. Uncomment the `[mcp_servers.gmail]` block in `config.toml`. Done —
   `jarvis` now mounts ~15 Gmail tools (search, read, draft, send, labels).

Gotcha: while the OAuth app is in "Testing" status, Google expires refresh
tokens after 7 days. Once everything works, set the app's publishing status
to **In production** (no verification needed for personal use; you'll see a
warning screen once during re-auth) and the token becomes long-lived.

Calendar needs none of this: the EventKit tools read whatever the macOS
Calendar app shows, so adding your Google account under System Settings →
Internet Accounts (Calendars on) puts Google Calendar in Jarvis's view.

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
- [x] Phase 4 (v1) — `jarvis voice`: push-to-talk mic → Whisper (mlx-whisper) → agent → Kokoro TTS; plus `send_imessage` tool (confirmation-gated)
- [x] Phase 4b — `jarvis voice --wake`: hands-free "hey jarvis" activation (openWakeWord) with silence-based end-of-speech, sentence-streamed TTS, live partial transcription, and follow-up windows (no wake word needed mid-conversation)
- [x] Phase 4c — voice system control: volume, mute, brightness, dark mode, screenshots, Wi-Fi, lock/sleep (sleep gated), system status, open/quit apps, and running the user's macOS Shortcuts
- [x] Phase 6 — custom agent framework: `[agents.<name>]` in config defines a specialist (own prompt + tool whitelist) on the shared runtime; `jarvis agent <name>` talks to it directly, and the main assistant delegates via auto-registered `consult_<name>` tools. Ships with `diet` (food photo analysis via the local vision model, meal/macro logging) and `trainer` (check-ins, adaptive plans, training log)
- [ ] Phase 5b — digest feedback loop, LoRA fine-tuning on accumulated preferences (MLX)
