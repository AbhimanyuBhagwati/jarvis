"""Web UI backend tests: auth, REST endpoints, and a full WebSocket turn.

Needs Ollama running. Run: uv run pytest tests/test_ui.py -v
"""

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))

from fastapi.testclient import TestClient

from jarvis.server import app, ui_token

client = TestClient(app)
AUTH = {"Authorization": f"Bearer {ui_token()}"}


def test_index_serves_html_without_auth():
    r = client.get("/")
    assert r.status_code == 200 and "<title>Jarvis</title>" in r.text


def test_api_rejects_missing_and_wrong_tokens():
    assert client.get("/api/status").status_code == 401
    assert client.get(
        "/api/status", headers={"Authorization": "Bearer wrong"}
    ).status_code == 401
    assert client.post("/api/login", json={"token": "nope"}).status_code == 401


def test_login_accepts_real_token():
    assert client.post("/api/login", json={"token": ui_token()}).json()["ok"]


def test_status_endpoint():
    st = client.get("/api/status", headers=AUTH).json()
    assert st["tools"] >= 29
    assert set(st["agents"]) >= {"main", "diet", "trainer", "coach"}


def test_models_endpoint():
    md = client.get("/api/models", headers=AUTH).json()
    assert any("qwen3" in m for m in md["models"])


def test_tools_endpoint_marks_gates_and_owners():
    tl = client.get("/api/tools", headers=AUTH).json()["tools"]
    by_name = {t["name"]: t for t in tl}
    assert by_name["send_imessage"]["gated"]
    assert by_name["log_meal"]["owner"] == "diet"
    assert by_name["web_search"]["owner"] == "main"


def test_memory_endpoint():
    m = client.get("/api/memory", headers=AUTH).json()
    assert isinstance(m["facts"], list) and "persona" in m


def test_config_update_roundtrip():
    st = client.get("/api/status", headers=AUTH).json()
    r = client.post("/api/config", headers=AUTH, json={"user": st["user"]}).json()
    assert r["ok"] and "user" in r["changed"]


def test_websocket_rejects_bad_token():
    with client.websocket_connect("/ws?agent=main&token=wrong") as ws:
        ev = ws.receive_json()
        assert ev["type"] == "error" and "unauthorized" in ev["message"]


def test_real_uvicorn_serves_websockets():
    """TestClient bypasses uvicorn's network stack, so a missing websockets
    library shipped invisibly once. This runs the real server briefly."""
    import json
    import socket
    import threading
    import time

    import uvicorn
    from websockets.sync.client import connect

    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8799, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(50):
        try:
            socket.create_connection(("127.0.0.1", 8799), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    try:
        with connect("ws://127.0.0.1:8799/ws?agent=main&token=wrong") as ws:
            ev = json.loads(ws.recv())
            assert ev["type"] == "error" and "unauthorized" in ev["message"]
    finally:
        server.should_exit = True


def test_websocket_chat_turn():
    with client.websocket_connect(f"/ws?agent=main&token={ui_token()}") as ws:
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
