"""Live integration tests: network, local models, MCP, and the real CLI.

Slower (~1-2 min) and needs Ollama + internet.
Run: uv run pytest tests/test_live.py -v
"""

import pathlib
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))

from jarvis.config import Config
from jarvis.voice import SAMPLE_RATE, VoiceIO

CFG = Config.load()
PROJECT = pathlib.Path(__file__).parents[1]


def test_web_search_returns_results():
    from jarvis.tools.web import web_search

    out = web_search("Ollama local LLM", max_results=3)
    assert "http" in out and "No results" not in out


def test_ytmusic_search():
    from jarvis.tools.music_yt import _yt

    hits = _yt().search("lofi hip hop", filter="songs", limit=2)
    assert hits and hits[0].get("videoId")


def test_digest_sources_fetch():
    from jarvis.digest import _fetch_arxiv, _fetch_rss

    papers = _fetch_arxiv(["cs.AI"])
    assert len(papers) > 5 and all(p["link"] for p in papers[:5])
    news = _fetch_rss(["https://news.ycombinator.com/rss"])
    assert len(news) > 5


def test_calendar_graceful_without_permission():
    from jarvis.tools.calendar import list_calendar_events

    try:
        out = list_calendar_events(days=1)
        assert isinstance(out, str)  # permission granted: real listing
    except RuntimeError as e:
        assert "Calendar access" in str(e)  # denied: honest error


def test_mcp_mount_and_call(tmp_path):
    server = tmp_path / "srv.py"
    server.write_text(
        "from mcp.server.fastmcp import FastMCP\n"
        "mcp = FastMCP('t')\n"
        "@mcp.tool()\n"
        "def double(n: int) -> int:\n"
        "    'Double a number.'\n"
        "    return n * 2\n"
        "mcp.run()\n"
    )
    from jarvis.mcp_client import MCPManager
    from jarvis.tools import REGISTRY

    mgr = MCPManager()
    n = mgr.mount("t", sys.executable, [str(server)], None, False)
    assert n == 1
    assert "12" in REGISTRY["t_double"].fn(n=6)
    del REGISTRY["t_double"]


def test_tts_stt_loopback():
    v = VoiceIO(CFG)
    samples, rate = v.synthesize("Testing the voice pipeline end to end.")
    assert len(samples) > rate  # at least a second of audio
    n16 = int(len(samples) * SAMPLE_RATE / rate)
    audio = np.interp(
        np.arange(n16) / SAMPLE_RATE, np.arange(len(samples)) / rate, samples
    ).astype("float32")
    text = v.transcribe(audio).lower()
    assert "voice" in text and "pipeline" in text


def test_wake_word_detects_and_rejects():
    v = VoiceIO(CFG)
    def to_pcm(text):
        s, r = v.synthesize(text)
        n = int(len(s) * SAMPLE_RATE / r)
        a = np.interp(np.arange(n) / SAMPLE_RATE, np.arange(len(s)) / r, s)
        pcm = np.concatenate([np.zeros(SAMPLE_RATE), a, np.zeros(SAMPLE_RATE)])
        return (np.clip(pcm, -1, 1) * 32767).astype(np.int16)

    def peak(pcm):
        v._ensure_wake().reset()
        best = 0.0
        for i in range(0, len(pcm) - 1280, 1280):
            best = max(best, v.wake_score(pcm[i:i + 1280]))
        return best

    assert peak(to_pcm("Hey Jarvis!")) > 0.5
    assert peak(to_pcm("What a lovely afternoon outside.")) < 0.5


@pytest.mark.parametrize("prompt,expect", [
    ("what time is it right now? answer briefly", ""),
])
def test_cli_end_to_end(prompt, expect):
    r = subprocess.run(
        ["uv", "run", "jarvis", "-c", prompt],
        capture_output=True, text=True, cwd=PROJECT, timeout=180,
    )
    assert r.returncode == 0, r.stderr[-500:]
    assert len(r.stdout.strip()) > 0
