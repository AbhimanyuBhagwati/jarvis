# Jarvis

A local-first personal AI assistant that lives on this Mac. It talks, listens,
sees, remembers, learns, and acts — and nothing ever leaves the machine: the
language models, the voice pipeline, the vision, your food photos, your
memory database. All of it runs on the M3 Max.

Built in one very long day (July 3–4, 2026). Two companion documents:

- **[docs/architecture.html](docs/architecture.html)** — the interactive
  map: a draggable graph of every module, the pipelines, the full tool
  catalog, and the 16 local-model failure modes found and fixed.
- **[docs/how-it-works.md](docs/how-it-works.md)** — the deep dive: how
  every subsystem works and why it's built that way, from the agent loop
  and KV-cache budgeting to embeddings, wake-word models, MCP, and the
  macOS permission maze. Read this to *learn* the codebase.

## What it can do

- **Converse by voice, hands-free** — say *"hey jarvis"*, talk naturally,
  follow up without repeating the wake word. Your words appear live as you
  speak; replies start speaking mid-generation (~1s).
- **Control the Mac** — volume, brightness, dark mode, screenshots, Wi-Fi,
  lock/sleep, open/quit apps, run your macOS Shortcuts.
- **Play music** — YouTube Music search + playback in the browser
  (`music = "apple"` in config switches back to Apple Music).
- **Calendar** — read and create events via EventKit (works with Google
  Calendar through macOS Internet Accounts).
- **Notes** — write, read, search, open; plus **dictation mode**: "take a
  note" and everything you say becomes note content until you pause; silence
  auto-saves.
- **See** — *"look at me — do I seem tired?"* captures a camera frame and
  answers via the local vision model. Food photos texted to yourself get
  found, analyzed, and logged as meals with calories/macros.
- **Remember and learn** — every conversation feeds a fact store; a nightly
  reflection job consolidates memory and rewrites a persona briefing that
  shapes every future conversation. Say "remember…", "what do you know about
  me?", "forget that".
- **Be proactive** — a personalized arXiv + news digest every morning at
  8:00, a movies/shows/events "weekend radar" every Friday at 17:00, memory
  reflection at 3:00. All scheduled via launchd (they run on wake if the Mac
  slept through the hour).
- **Specialist agents** — a dietitian, a personal trainer, and a
  motivational coach, each with its own instructions and tools on the shared
  runtime. Main Jarvis routes to them automatically, or talk directly:
  `jarvis agent diet`.
- **Search + read the web** — DuckDuckGo search plus full-page reading via
  an MCP server. Trip planning composes these: it asks your preferences,
  researches, and saves a day-by-day itinerary note.
- **iMessage** — send messages (always asks confirmation first).

## Quickstart

```sh
ollama serve                       # or set the Ollama app to open at login
ollama pull qwen3:30b-instruct     # chat brain (~19 GB) — gemma4 (vision) and
                                   # nomic-embed-text are likely already present
uv sync
uv run jarvis                      # text chat
uv run jarvis voice --wake         # the real experience
```

All commands:

| Command | What |
|---|---|
| `jarvis ui` | web interface at localhost:8765 — chat, agent/model switching, tool + memory viewer |
| `jarvis` | text chat REPL (`/tools`, `/reset`, `/quit`) |
| `jarvis -c "…"` | one-shot message |
| `jarvis voice` | push-to-talk voice (⏎ to start/stop) |
| `jarvis voice --wake` | hands-free: "hey jarvis" + follow-up windows |
| `jarvis agent diet\|trainer\|coach` | talk to a specialist directly |
| `jarvis digest` | build the morning digest now |
| `jarvis suggest` | build the weekend radar now |
| `jarvis reflect` | consolidate memory + refresh persona now |
| `jarvis schedule` | (re)install the three launchd jobs |

## How it works (short version)

```
you (voice/text) → cli.py → Agent loop (agent.py) → LLM wrapper (llm.py) → Ollama
                                 ↓                        ↓
                        tool registry (tools/)     memory (SQLite + embeddings)
                                 ↓
             specialists via consult_* (custom.py: [agents.*] in config.toml)
```

- **The agent loop is homegrown** (~120 lines): stream the model, execute
  tool calls (in parallel when safe), feed results back, repeat. No
  LangChain.
- **Tools are plain functions** with an `@tool` decorator — type hints
  become the JSON schema, the docstring is what the model reads. Anything
  that acts on the world (send, delete, sleep) registers with
  `requires_confirmation=True` and the CLI asks y/n first; gated tools
  refuse to run in headless scheduled jobs.
- **Specialists are config, not code**: an `[agents.name]` block with a
  prompt and a tool whitelist. Each also becomes a `consult_name` tool so
  the main assistant can delegate. Tools claimed by a specialist are hidden
  from the generalist, forcing real routing.
- **Memory** ([memory.py](src/jarvis/memory.py)): every message logged;
  session end distills durable facts *from your words only* (the model's own
  text once laundered a fabrication into "fact"); every turn injects the
  current time + top-3 relevant facts; nightly reflection merges duplicates
  (archive-first, with a size-change guard) and rewrites the persona.
- **Voice** ([voice.py](src/jarvis/voice.py)): openWakeWord ("hey jarvis")
  → energy-VAD recording with live partial transcription → mlx-whisper
  (GPU) → agent → sentence-streamed Kokoro TTS. Models warm at startup;
  a repetition filter drops Whisper's music-induced hallucinations.
- **Models** (all local, via Ollama): `qwen3:30b-instruct` chat brain,
  `gemma4` vision (food photos, camera), `nomic-embed-text` embeddings,
  Whisper large-v3-turbo STT, Kokoro TTS.
- **MCP**: servers under `[mcp_servers.*]` mount their tools into the same
  registry (fetch is on by default; a ready-to-uncomment Gmail block adds
  ~15 mail tools once the OAuth walkthrough below is finished).

## Configuration

Everything lives in [config.toml](config.toml): model & context size,
assistant/user names, TTS voice + speed, follow-up window, music backend,
notes folder, digest interests & sources & hours, city (for local event
suggestions), vision model, MCP servers, and the specialist agent
definitions. Edit and restart — no code changes needed for any of it.

## macOS permissions (one-time, per terminal app)

| Permission | Enables |
|---|---|
| Microphone | voice mode |
| Camera | `look_through_camera` |
| Full Disk Access | food photos from Messages |
| Screen Recording | screenshots |
| Automation (Music, System Events, Messages) | prompts appear on first use |
| Calendars | calendar tools — run one calendar query from your terminal to trigger the prompt |

Also: set the **Ollama app to open at login** so the 3:00/8:00/17:00
scheduled jobs work after reboots.

## Gmail setup (one-time, currently paused)

Jarvis talks to Gmail through the [Gmail AutoAuth MCP server](https://github.com/GongRzhe/Gmail-MCP-Server).
OAuth keys are already at `~/.gmail-mcp/gcp-oauth.keys.json` (project
`elegant-cipher-501413-q6`). To finish:

1. Google Cloud Console → the project's **Audience** page → either add your
   Gmail as a test user, or click **Publish app** (simpler, and stops Google
   expiring the token every 7 days).
2. `npx @gongrzhe/server-gmail-autoauth-mcp auth` → sign in → Advanced →
   continue past the unverified-app warning → Allow.
3. Uncomment the `[mcp_servers.gmail]` block in config.toml. Sends and
   deletes are pre-gated behind confirmation.

## Lessons: the failure-mode catalog

Sixteen distinct local-model failure modes were found by *using* the
assistant and fixed the same day — phantom actions, fabrication on tool
failure, memory poisoning, persona overreach, phantom verification,
sycophantic capitulation, Whisper music hallucinations, and more. The full
numbered table with fixes is in
[docs/architecture.html](docs/architecture.html). They double as the seed
test suite for TraceForge regression testing (planned).

## Roadmap

- [x] Phases 0–6: agent loop · tools · memory · MCP · proactive jobs ·
      reflection/persona · voice (wake word, streaming TTS, dictation) ·
      system control · vision (photos + camera) · specialist agents
- [ ] Async voice loop — keep listening while long tasks run in the
      background; results queue and speak when ready
- [ ] Camera watch mode — continuous frames for live back-and-forth
- [ ] Barge-in (interrupt Jarvis mid-sentence)
- [ ] Trust layer — verify claims against the tool trace before speaking
- [ ] TraceForge regression suite over the failure-mode catalog
- [ ] Gmail (finish OAuth), digest feedback loop, LoRA fine-tuning (MLX)

## Project layout

```
config.toml              everything configurable, incl. specialist agents
docs/architecture.html   interactive architecture map (open in a browser)
src/jarvis/
  cli.py                 entry point: chat, voice loop, dictation, actions
  agent.py               the loop: stream → tools → repeat
  llm.py                 Ollama wrapper (only file that knows the backend)
  memory.py              episodic log, facts, persona, embeddings
  reflect.py             nightly consolidation + persona
  digest.py / suggest.py morning digest / weekend radar
  scheduler.py           launchd job installer
  voice.py               wake word, STT, TTS, speech streaming
  custom.py              specialist-agent framework + delegation
  mcp_client.py          MCP server mounting
  tools/                 the registry and every capability
```
