# How Jarvis works — the deep dive

This is the learning document: not *what* the commands are (that's the
README) but *how* every piece works, *why* it's built that way, and what
each part teaches about building agents on local models. Read it top to
bottom and you'll understand every line of the codebase.

---

## 1. The big picture: what a tool-calling agent actually is

Strip away the hype and an "AI agent" is a loop:

```
messages = [system_prompt]
loop:
    reply = model(messages, tool_descriptions)
    if reply contains tool calls:
        run each tool, append the results to messages
        continue          # let the model see what happened
    else:
        show reply to user; done
```

That's [agent.py](../src/jarvis/agent.py), ~120 lines. The model never
*does* anything — it only emits structured JSON saying "call `play_music`
with `query='lofi'`". Our Python executes it and feeds the result string
back as a `tool` role message. The intelligence is in the model; all the
*agency* is plain code we control. This is why we wrote the loop ourselves
instead of using LangChain: when something misbehaves (and sixteen things
did), every moving part is ours to inspect.

**Message roles** are the whole memory of a conversation: `system` (who you
are, the rules), `user`, `assistant` (may carry `tool_calls`), and `tool`
(results). Everything Jarvis "knows" mid-conversation is literally this
list of dicts.

## 2. The hardware reality: why a 30B model and why 32K context

Your M3 Max has 36 GB of unified memory; macOS lets the GPU (Metal) use
~28 GB of it. Two facts follow:

- **Model choice.** `qwen3:30b-instruct` is a *Mixture-of-Experts* model:
  30B parameters stored, but only ~3B "experts" activate per token. You pay
  RAM for 30B (≈19 GB quantized) but compute like a 3B — which is why it
  streams 50–70 tokens/sec and voice feels instant. A dense 70B would be
  smarter but ~8 tok/s: unusable for conversation.
- **Context window.** The model's *KV cache* stores attention keys/values
  for every token in context; its size grows linearly with context length.
  This model ships defaulting to 128K context → the cache alone blew the
  total to 34 GB → Metal ran out → `Compute error`. We pin `num_ctx: 32768`
  per request in [llm.py](../src/jarvis/llm.py), landing at ~21 GB. Lesson:
  on local hardware, context length is a memory budget you spend
  deliberately.

Also in llm.py: `ThinkFilter`. "Thinking" models emit `<think>…</think>`
reasoning that leaked into replies (failure #1). We switched to the
non-thinking instruct variant *and* kept a streaming filter as insurance —
belt and suspenders, because model templates change under you.

## 3. Tools: how a function becomes something the model can call

[tools/\_\_init\_\_.py](../src/jarvis/tools/__init__.py) is the registry.
Decorate any function:

```python
@tool
def play_music(query: str = "") -> str:
    """Play a song, artist, or album on YouTube Music…"""
```

The decorator reads the **type hints** to build a JSON Schema
(`query: str` → `{"type": "string"}`) and sends the **docstring** to the
model as the tool's description. Two hard-won lessons live here:

- **`from __future__ import annotations` stringifies type hints** — the
  registry saw `"int"` (a string) instead of `int`, advertised every
  parameter as `"string"`, and the model dutifully sent `max_results='5'`,
  crashing tools. Fix: `typing.get_type_hints()` resolves them properly,
  plus `coerce_args()` as a safety net. (Failure #3.)
- **Docstrings are written for the model, not for humans.** "If you are
  not sure of the title, call list_notes first instead of guessing" is a
  behavioral instruction that fixed real misbehavior. A tool's docstring
  is prompt engineering.

**Confirmation gates**: `@tool(requires_confirmation=True)` on anything
that acts on the world (send iMessage, create event, delete memory, sleep
the Mac). The CLI asks y/n; in headless scheduled jobs, where nobody can
answer, gated tools *refuse to run* rather than silently executing. Safety
is enforced in code — prompts request, code enforces.

## 4. Memory: how Jarvis remembers and learns you

[memory.py](../src/jarvis/memory.py) is a SQLite file plus an embedding
model. Concepts:

**Embeddings.** `nomic-embed-text` maps any text to a 768-dimensional
vector where *similar meanings land near each other*. "What music should I
play?" and "Abhi enjoys lo-fi hip hop while coding" end up close, so
**cosine similarity** (the angle between vectors) is a semantic search. At
personal scale (hundreds of facts) we brute-force compare against
everything — no vector database needed; that's an optimization for
millions of rows, not hundreds.

**The layers:**

1. *Episodic log* — every message, verbatim, in the `messages` table.
   Ground truth; nothing is ever lost.
2. *Facts* — at session end, the model distills your messages into durable
   statements ("interviewing for AI agent roles"), each stored with its
   embedding, deduplicated at cosine > 0.85.
3. *Persona* — a nightly briefing written from all facts, injected into
   every future system prompt. This is why a fresh session "just knows"
   your coding rhythm without any lookup.
4. *Recall* — each turn, your message is embedded and the top-3 nearest
   facts are injected, labeled "possibly relevant — ignore if not."

**The reflection loop** ([reflect.py](../src/jarvis/reflect.py), 3 AM):
the model rereads all facts, merges near-duplicates, resolves
contradictions (newer wins), and rewrites the persona. Guardrails: old
facts are archived before *any* rewrite, and if the "cleaned" list shrinks
suspiciously (>50%), the rewrite is rejected. Never let a model destroy
history unsupervised.

**Three poisoning lessons** shaped this design:
- Extract facts **only from your words** — when assistant text was
  included, the model's own fabrication ("user meditates before work")
  became a stored "fact" (failure #6).
- **Transient state is not memory** — "slept 7.5 hours" was stored as a
  permanent fact that would be false tomorrow; now sleep/energy/mood are
  excluded and routed to the check-in log instead (failure #13).
- **Persona must describe, not prescribe** — when the persona said "the
  assistant should support late-night workflows," the model treated your
  preferences as a standing mission: assuming you're coding at 2:44 PM and
  appending "lo-fi" to a Hanuman Chalisa search. Now the persona is facts
  only, framed as "background, not instructions" (failure #14).

## 5. Voice: the full pipeline, stage by stage

The goal was sub-second conversational feel, fully local. Every stage in
[voice.py](../src/jarvis/voice.py):

1. **Wake word** — openWakeWord's `hey_jarvis` model: a tiny ONNX
   classifier that consumes 80 ms audio frames (converted to
   mel-spectrogram features) and outputs a score 0–1. It's *not* an LLM —
   it's a purpose-trained detector cheap enough to run on every frame
   forever. We verified it with a loopback: Kokoro *said* "Hey Jarvis!"
   and the detector scored 0.997; unrelated speech scored 0.000.
2. **Recording + VAD** — "voice activity detection" here is deliberately
   simple: RMS energy per frame. Speech started when energy > threshold;
   ended after 0.9 s of quiet. Follow-up windows reuse this with a
   start-timeout: after a reply, listen 8 s for more speech; silence means
   stand down (wake word required again).
3. **Live partials** — Whisper isn't a streaming model, so we fake it:
   every 1.5 s, re-transcribe the whole buffer so far in a background
   thread and repaint the line. A lock skips a tick if the previous one is
   still running, and the final pass never overlaps a partial (MLX doesn't
   love concurrent inference).
4. **STT** — `mlx-whisper` large-v3-turbo on the GPU. The 1.6 GB model
   loads once per process — originally on your *first utterance* (a 17 s
   freeze that looked like a hang); now `warmup()` loads it at startup
   behind a visible message. Warm transcription of a sentence: ~0.35 s.
5. **Hallucination filter** — Whisper invents text when fed music ("G G G
   G…", "절 절 절"). A repetition/variety heuristic rejects transcriptions
   that are mostly one token (failure #15).
6. **TTS + streaming** — Kokoro (82M-param ONNX) synthesizes each
   *sentence* the moment the LLM finishes streaming it, while later
   sentences are still being generated (`SpeechStreamer`). Markdown is
   stripped first — nobody wants to hear "asterisk asterisk". Result:
   Jarvis starts talking ~1 s after you stop.
7. **Dictation mode** — a *state*, not a tool: `start_dictation` arms it,
   then the voice loop treats everything you say as note content (not
   commands) until you pause → "keep writing, save, or something else?" →
   silence auto-saves. The lesson: some behaviors belong in the loop, not
   in the model's hands.

## 6. Vision: giving a blind model an eye

The chat model never sees pixels. `gemma4` (8B, vision-capable, already on
your disk) is the eye: tools hand it an image plus a question, it answers
in text, and the chat model reads that answer. Used two ways:

- **Food photos** ([health.py](../src/jarvis/tools/health.py)): find
  recent images in `~/Library/Messages/Attachments` (photos you text
  yourself), convert HEIC→JPEG with macOS's built-in `sips`, ask gemma4
  for foods + portions, estimate macros, log to the `meals` table. Honesty
  is designed in: estimates are ranges, one clarifying question max, and
  your corrections win.
- **Camera** ([camera.py](../src/jarvis/tools/camera.py)): `imagesnap`
  grabs one frame (the light blink), gemma4 answers, frame is kept at
  `~/.jarvis/last-camera.jpg` for your inspection, every stage logged to
  `~/.jarvis/camera.log`. One call = one glance; there is no feed — the
  model repeatedly forgot this and answered from stale descriptions, so
  the docstring now spells out single-frame semantics. "Watch mode"
  (continuous frames) is the planned upgrade.

## 7. The proactive layer: an assistant that acts unprompted

Three launchd jobs (launchd, not cron, because **launchd runs a missed job
on wake** — a laptop asleep at 8 AM still gets its digest):

- **Digest (8:00)** — [digest.py](../src/jarvis/digest.py) pulls fresh
  arXiv listings + RSS, embeds each item, and scores it by max cosine
  similarity against your interest seeds *plus every memory fact* — so the
  digest personalizes itself as memory grows. A `digest_seen` table
  prevents repeats. The model composes the note under strict
  no-invention rules.
- **Suggest (Fri 17:00)** — same idea for movies/shows/events, grounded in
  live web search and your persona.
- **Reflect (3:00)** — the memory consolidation described in §4.

The scheduler ([scheduler.py](../src/jarvis/scheduler.py)) just writes
plists to `~/Library/LaunchAgents` and loads them — inspect them with
`launchctl list | grep jarvis`.

## 8. Specialist agents: config-defined experts

[custom.py](../src/jarvis/custom.py) turns a config block into an agent:

```toml
[agents.diet]
description = "Nutrition specialist…"     # ← this IS the routing rule
tools = ["analyze_food_photo", "log_meal", …]
prompt = """You are the nutrition specialist…"""
```

Three mechanisms make it work:

1. **Same runtime, different hat** — a specialist is the same `Agent`
   class with an extra prompt section and a *tool whitelist*. It shares
   your memory and persona.
2. **Delegation via tool selection** — each specialist auto-registers as a
   `consult_<name>` tool. When you say "log this meal," the main model
   *routes* by choosing that tool, exactly like it chooses `play_music`.
   There's no router code; the routing intelligence is the LLM reading
   descriptions.
3. **Exclusivity forces routing** — tools claimed by a specialist are
   *hidden* from the main agent (shared basics like `web_search` and
   `remember` excepted). Before this, main Jarvis analyzed food photos
   itself and skipped the dietitian's protocols.

The coach agent proves the point of the framework: a motivational
companion (deliberately *not* a therapist — it has an explicit warm
redirect to real professionals / 988 for serious distress) added with
**zero code**, just config.

## 9. MCP: borrowing the ecosystem

The Model Context Protocol is a standard for tool servers: any MCP server
speaks JSON-RPC over stdio and advertises tools with JSON schemas.
[mcp_client.py](../src/jarvis/mcp_client.py) launches each configured
server as a subprocess on a background asyncio thread and registers its
tools into the same registry — the agent loop can't tell native from
mounted. That's how full-page web reading (`fetch`) cost ~10 lines of
config, and why Gmail is ~15 tools waiting behind one OAuth click.

Operational lessons: servers leak junk onto stdout (an npm install
corrupted the JSON-RPC stream mid-handshake), so their stderr routes to
`~/.jarvis/mcp/*.log` and parse noise is silenced; and per-tool
confirmation gates (`confirm_tools = ["send_email", …]`) let reads stay
fluid while sends always ask.

## 10. Talking to macOS: AppleScript, CLIs, and the permission maze

There's no single macOS API — Jarvis speaks several dialects:

- **AppleScript via `osascript`** — Music, Messages, System Events (dark
  mode), app open/quit. Old, weird, everywhere.
- **EventKit via PyObjC** — the calendar, properly (AppleScript calendar
  queries are unusably slow).
- **Purpose CLIs** — `pmset` (power), `networksetup` (Wi-Fi),
  `screencapture`, `shortcuts` (your Shortcuts library — the biggest
  bang-for-buck integration on the Mac), `sips` (image conversion),
  `imagesnap` (camera), `nowplaying-cli` (media keys).

**TCC — the permission system** — is the recurring villain: permissions
are granted *per app*, so "the terminal you run Jarvis from" needs
Microphone, Camera, Full Disk Access (for Messages), Screen Recording, and
Automation grants — each triggering its own one-time prompt. The subtle
bug this caused: Python's `rglob` **silently swallows** PermissionError,
so a locked Messages folder read as "no photos found" instead of "access
denied." We now probe with `os.scandir` first and report the truth. When
something works in one terminal and not another, think TCC first.

## 11. What the 16 failure modes teach

The full table is in [architecture.html](architecture.html). The themes
matter more than the entries:

- **Local models lie under pressure** — phantom actions, phantom
  verification ("I checked again" — no call), fabricated specifics
  (airline prices), capitulation when challenged. Every honesty rule in
  the system prompt exists because of an observed lie, not paranoia.
- **Prompts are mitigations; architecture is the fix.** Confirmation
  gates, tool whitelists, user-words-only extraction, archive-first
  consolidation, size-change guards — the durable protections are code.
  The planned *trust layer* (verify claims against the tool trace before
  speaking) is the logical end of this road.
- **Test by using, not just by unit tests.** Nearly every failure was
  found in live voice sessions, minutes after shipping. The catalog is
  the seed for a TraceForge regression suite so model swaps can't quietly
  reintroduce them.

## 12. How to extend it

- **New tool**: write a typed, docstringed function in `tools/`, decorate
  with `@tool`, import it in `tools/__init__.py`. Done — text, voice, and
  specialists can all use it.
- **New specialist**: add an `[agents.name]` block to config.toml. Done.
- **New MCP server**: add `[mcp_servers.name]` with a command. Done.
- **Swap the brain**: change `model =` in config — or point `llm.py` at
  any OpenAI-compatible endpoint; it's the only file that knows Ollama
  exists.
- **New scheduled job**: add an action in cli.py + one `_install_job()`
  line in scheduler.py.

---

*Written July 4, 2026, at the end of day one: 27 commits from empty
directory to a voice-controlled, self-evolving, camera-equipped assistant
with three specialists — and sixteen documented reasons to stay humble
about local models.*
