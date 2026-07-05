"""Web UI backend tests: REST endpoints + a full WebSocket chat turn.

Needs Ollama running. Run: uv run pytest tests/test_ui.py -v
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))

from fastapi.testclient import TestClient

from jarvis.server import app

client = TestClient(app)


def test_index_serves_html():
    r = client.get("/")
    assert r.status_code == 200 and "<title>Jarvis</title>" in r.text


def test_status_endpoint():
    st = client.get("/api/status").json()
    assert st["tools"] >= 29
    assert set(st["agents"]) >= {"main", "diet", "trainer", "coach"}


def test_models_endpoint():
    md = client.get("/api/models").json()
    assert any("qwen3" in m for m in md["models"])


def test_tools_endpoint_marks_gates_and_owners():
    tl = client.get("/api/tools").json()["tools"]
    by_name = {t["name"]: t for t in tl}
    assert by_name["send_imessage"]["gated"]
    assert by_name["log_meal"]["owner"] == "diet"
    assert by_name["web_search"]["owner"] == "main"


def test_memory_endpoint():
    m = client.get("/api/memory").json()
    assert isinstance(m["facts"], list) and "persona" in m


def test_config_update_roundtrip():
    st = client.get("/api/status").json()
    r = client.post("/api/config", json={"user": st["user"]}).json()
    assert r["ok"] and "user" in r["changed"]


def test_websocket_chat_turn():
    with client.websocket_connect("/ws?agent=main") as ws:
        ws.send_json({"type": "chat", "text": "what time is it? one short line"})
        text, saw_done = "", False
        for _ in range(200):
            ev = ws.receive_json()
            if ev["type"] == "text":
                text += ev["chunk"]
            elif ev["type"] == "done":
                saw_done = True
                break
        assert saw_done and len(text.strip()) > 0
