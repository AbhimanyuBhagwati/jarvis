"""Local web UI backend: FastAPI + WebSocket chat over the existing agent.

Design notes for contributors:
- One WebSocket per chat session; each gets its own Agent (main or a
  specialist via ?agent=name) sharing the process-wide LLM and registry.
- The agent loop is synchronous by design; turns run in a worker thread and
  events bridge back through the event loop (loop.call_soon_threadsafe).
- Confirmation gates surface as {"type":"confirm"} events; the browser
  answers with confirm_reply. No reply within 120s = declined.
- config.toml edits go through tomlkit so comments survive.
"""

from __future__ import annotations

import asyncio
import secrets
import threading
import uuid
from pathlib import Path

import tomlkit
from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response

from .agent import Agent
from .config import ROOT, Config
from .custom import build_agent, generalist_tool_names, register_consult_tools
from .llm import LLM
from .memory import get_memory
from .tools import REGISTRY

app = FastAPI(title="Jarvis", version="0.1.0")
WEB_DIR = Path(__file__).resolve().parents[2] / "web"


def ui_token() -> str:
    """Auto-generated shared secret; shown by `jarvis ui`, entered once per
    browser. Matters most when binding beyond localhost."""
    path = Path(Config.load().data_dir).expanduser() / "ui-token"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_urlsafe(24))
        path.chmod(0o600)
    return path.read_text().strip()


def require_auth(request: Request) -> None:
    if request.headers.get("authorization", "") != f"Bearer {ui_token()}":
        raise HTTPException(status_code=401, detail="unauthorized")


AUTH = [Depends(require_auth)]


@app.post("/api/login")
async def login(body: dict):
    if secrets.compare_digest(str(body.get("token", "")), ui_token()):
        return {"ok": True}
    raise HTTPException(status_code=401, detail="wrong token")

_llm: LLM | None = None
_llm_lock = threading.Lock()


def _get_llm() -> LLM:
    global _llm
    with _llm_lock:
        if _llm is None:
            cfg = Config.load()
            _llm = LLM(
                host=cfg.host,
                model=cfg.model,
                think=cfg.think,
                num_ctx=cfg.num_ctx,
                temperature=cfg.temperature,
                keep_alive=cfg.keep_alive,
            )
            _llm.sync_capabilities()
            register_consult_tools(cfg, _llm)
        return _llm


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status", dependencies=AUTH)
async def status():
    cfg = Config.load()
    mem = get_memory()
    return {
        "name": cfg.name,
        "user": cfg.user,
        "model": cfg.model,
        "tools": len(REGISTRY),
        "memories": mem.fact_count(),
        "agents": ["main", *cfg.agents.keys()],
    }


@app.get("/api/models", dependencies=AUTH)
async def models():
    import ollama

    cfg = Config.load()
    listed = ollama.Client(host=cfg.host).list().models
    return {"models": sorted(m.model for m in listed if m.model)}


@app.get("/api/tools", dependencies=AUTH)
async def tools():
    cfg = Config.load()
    main = set(generalist_tool_names(cfg) or REGISTRY)
    owner = {}
    for aname, spec in cfg.agents.items():
        for t in spec.get("tools", []):
            owner.setdefault(t, aname)
    return {
        "tools": [
            {
                "name": t.name,
                "description": t.description.split("\n")[0][:120],
                "gated": t.requires_confirmation,
                "owner": "main" if t.name in main else owner.get(t.name, "main"),
            }
            for t in sorted(REGISTRY.values(), key=lambda t: t.name)
        ]
    }


@app.get("/api/memory", dependencies=AUTH)
async def memory():
    mem = get_memory()
    return {"facts": mem.all_facts(), "persona": mem.get_kv("persona") or ""}


@app.post("/api/config", dependencies=AUTH)
async def update_config(body: dict):
    global _llm
    path = ROOT / "config.toml"
    doc = tomlkit.parse(path.read_text())
    changed = []
    for key in ("model", "name", "user", "tts_voice", "city"):
        if key in body and body[key]:
            doc[key] = body[key]
            changed.append(key)
    path.write_text(tomlkit.dumps(doc))
    with _llm_lock:
        _llm = None  # rebuilt with new settings on next use
    return {"ok": True, "changed": changed}


_voice = None
_voice_lock = threading.Lock()


def _get_voice():
    global _voice
    with _voice_lock:
        if _voice is None:
            from .voice import VoiceIO

            _voice = VoiceIO(Config.load())
        return _voice


@app.post("/api/transcribe", dependencies=AUTH)
async def transcribe(request: Request):
    """Body: 16 kHz mono 16-bit PCM WAV from the browser recorder."""
    import io
    import wave as wavmod

    import numpy as np

    data = await request.body()
    try:
        with wavmod.open(io.BytesIO(data)) as w:
            if w.getframerate() != 16000 or w.getnchannels() != 1:
                raise HTTPException(400, "expected 16kHz mono WAV")
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    except (wavmod.Error, EOFError) as e:
        raise HTTPException(400, f"bad wav: {e}") from e
    audio = pcm.astype("float32") / 32768.0
    text = await asyncio.to_thread(_get_voice().transcribe, audio)
    return {"text": text}


@app.post("/api/speak", dependencies=AUTH)
async def speak(body: dict):
    """Body: {"text": ...} → WAV audio of the reply, markdown stripped."""
    import io
    import wave as wavmod

    import numpy as np

    from .voice import speakable

    text = speakable(str(body.get("text", ""))).strip()[:1500]
    if not text:
        raise HTTPException(400, "nothing to say")
    samples, rate = await asyncio.to_thread(_get_voice().synthesize, text)
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wavmod.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return Response(content=buf.getvalue(), media_type="audio/wav")


@app.websocket("/ws")
async def ws_chat(sock: WebSocket):
    await sock.accept()
    if not secrets.compare_digest(sock.query_params.get("token", ""), ui_token()):
        await sock.send_json({"type": "error", "message": "unauthorized"})
        await sock.close(code=4401)
        return
    agent_name = sock.query_params.get("agent", "main")
    cfg = Config.load()
    llm = _get_llm()
    loop = asyncio.get_running_loop()
    outbox: asyncio.Queue = asyncio.Queue()
    confirms: dict[str, tuple[threading.Event, dict]] = {}

    def push(event: dict) -> None:
        loop.call_soon_threadsafe(outbox.put_nowait, event)

    def on_text(chunk: str) -> None:
        push({"type": "text", "chunk": chunk})

    def on_tool(name: str, args: dict) -> None:
        push({"type": "tool", "name": name,
              "args": {k: str(v)[:120] for k, v in args.items()}})

    def confirm(name: str, args: dict) -> bool:
        cid = uuid.uuid4().hex[:8]
        ev, slot = threading.Event(), {"ok": False}
        confirms[cid] = (ev, slot)
        push({"type": "confirm", "id": cid, "name": name,
              "args": {k: str(v)[:200] for k, v in args.items()}})
        ev.wait(timeout=120)
        return slot["ok"]

    try:
        if agent_name == "main":
            agent = Agent(cfg, llm, on_text=on_text, on_tool=on_tool,
                          confirm=confirm, tool_names=generalist_tool_names(cfg))
        else:
            agent = build_agent(agent_name, cfg, llm, on_text=on_text,
                                on_tool=on_tool, confirm=confirm)
    except KeyError as e:
        await sock.send_json({"type": "error", "message": e.args[0]})
        await sock.close()
        return

    async def sender():
        while True:
            await sock.send_json(await outbox.get())

    send_task = asyncio.create_task(sender())
    try:
        while True:
            msg = await sock.receive_json()
            if msg.get("type") == "chat" and msg.get("text", "").strip():

                def run(text=msg["text"]):
                    try:
                        agent.run_turn(text)
                    except Exception as e:
                        push({"type": "error", "message": str(e)})
                    push({"type": "done"})

                threading.Thread(target=run, daemon=True).start()
            elif msg.get("type") == "confirm_reply":
                pair = confirms.pop(msg.get("id", ""), None)
                if pair:
                    pair[1]["ok"] = bool(msg.get("ok"))
                    pair[0].set()
    except WebSocketDisconnect:
        pass
    finally:
        send_task.cancel()
        for ev, _slot in confirms.values():
            ev.set()  # unblock any waiting gate as declined
