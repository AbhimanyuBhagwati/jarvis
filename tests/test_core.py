"""Core unit tests: pure logic, schemas, config, and memory (temp DB).

Needs Ollama running only for the Memory tests (real embeddings).
Run: uv run pytest tests/test_core.py -v
"""

import pathlib
import sys
import threading

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))

from jarvis.config import Config
from jarvis.custom import SHARED_TOOLS, generalist_tool_names
from jarvis.llm import ThinkFilter, clean_content
from jarvis.memory import Memory, _parse_facts
from jarvis.tools import REGISTRY, tool_specs
from jarvis.voice import SpeechStreamer, VoiceIO, _plausible_speech, speakable

CFG = Config.load()


# ── llm: think filtering ────────────────────────────────────────────────
def _run_filter(chunks):
    out = []
    f = ThinkFilter(out.append)
    for c in chunks:
        f.feed(c)
    f.flush()
    return "".join(out)


def test_think_filter_wellformed():
    assert _run_filter(["<thi", "nk>reason", "ing</think>", "Hi", " there"]) == "Hi there"
    assert _run_filter(["<think>hmm</think>Answer"]) == "Answer"


def test_think_filter_passthrough():
    assert _run_filter(["Hi", " there"]) == "Hi there"
    assert _run_filter(["<b>bold</b> text"]) == "<b>bold</b> text"
    assert _run_filter(["<think>only reasoning, never closes"]) == ""


def test_clean_content():
    assert clean_content("<think>r</think>\n\nAnswer") == "Answer"
    assert clean_content("headless reasoning</think>\n\nAnswer") == "Answer"
    assert clean_content("plain answer") == "plain answer"


# ── voice: text utilities and streaming ─────────────────────────────────
def test_plausible_speech_rejects_hallucinations():
    assert not _plausible_speech("G G G G G G G G G G G G")
    assert not _plausible_speech("절 절 절 절 절 절 절 절 절 절")
    assert _plausible_speech("Can you play songs by Parmish Verma?")
    assert _plausible_speech("Mmm...")
    assert not _plausible_speech("")


def test_speakable_strips_markdown():
    assert speakable("Check [this paper](https://arxiv.org/abs/1) out!") == "Check this paper out!"
    assert "a link" in speakable("see https://example.com/x for details")
    assert speakable("**bold** and `code`") == "bold and code"


def test_speech_streamer_sentences():
    played = []
    s = SpeechStreamer(VoiceIO(CFG), player=played.append)
    for chunk in ["Hello there. How are", " you today? I am", " fine."]:
        s.feed(chunk)
    s.finish()
    assert played == ["Hello there.", "How are you today?", "I am fine."]


def test_speech_streamer_interrupt_drains():
    played = []
    cancel = threading.Event()
    s = SpeechStreamer(VoiceIO(CFG), player=played.append, cancel_event=cancel)
    s.interrupted.set()
    s.feed("Not spoken. Nor this.")
    s.finish()
    assert played == []


def test_voiceio_class_shape():
    for m in ("transcribe", "synthesize", "speak", "warmup", "listen",
              "wait_for_wake", "wake_score"):
        assert hasattr(VoiceIO, m), f"VoiceIO lost {m}"


# ── tool registry ───────────────────────────────────────────────────────
def test_every_tool_schema_is_sane():
    assert len(REGISTRY) >= 29
    for t in REGISTRY.values():
        assert t.description.strip(), f"{t.name} has no description"
        p = t.parameters
        assert p.get("type") == "object", t.name
        props = p.get("properties", {})
        for req in p.get("required", []):
            assert req in props, f"{t.name}: required {req} not in properties"
        for arg in t.arg_types:
            assert arg in props, f"{t.name}: arg_types has unknown {arg}"


def test_schema_types_resolved_not_stringified():
    ws = REGISTRY["web_search"]
    assert ws.parameters["properties"]["max_results"]["type"] == "integer"
    assert ws.arg_types["max_results"] is int


def test_coerce_args():
    ws = REGISTRY["web_search"]
    assert ws.coerce_args({"query": "x", "max_results": "5"})["max_results"] == 5
    wifi = REGISTRY["wifi_power"]
    assert wifi.coerce_args({"on": "true"})["on"] is True
    assert wifi.coerce_args({"on": "false"})["on"] is False


def test_tool_specs_whitelist():
    specs = tool_specs(["web_search", "nonexistent"])
    assert [s["function"]["name"] for s in specs] == ["web_search"]


def test_confirmation_gates_present():
    for gated in ("send_imessage", "create_calendar_event", "forget",
                  "sleep_mac", "quit_app"):
        assert REGISTRY[gated].requires_confirmation, gated


# ── config + specialist framework ───────────────────────────────────────
def test_config_agents_defined():
    for name in ("diet", "trainer", "coach"):
        assert name in CFG.agents, name
        assert CFG.agents[name].get("prompt", "").strip()
        assert CFG.agents[name].get("tools")


def test_specialist_exclusivity():
    main = set(generalist_tool_names(CFG))
    for spec in CFG.agents.values():
        for tname in set(spec["tools"]) - SHARED_TOOLS:
            assert tname not in main, f"specialist tool {tname} leaked to main agent"
    for shared in SHARED_TOOLS:
        if shared in REGISTRY:
            assert shared in main


# ── memory (temp DB, real embeddings) ───────────────────────────────────
@pytest.fixture()
def mem(tmp_path):
    import ollama

    return Memory(tmp_path / "t.db", ollama.Client(host=CFG.host), CFG.embed_model)


def test_memory_add_search_dedup(mem):
    assert mem.add_fact("User loves lo-fi hip hop while coding")
    assert mem.add_fact("User is planning a trip to Japan")
    assert not mem.add_fact("User loves lo-fi hip hop while coding")  # exact
    assert not mem.add_fact("User really loves lo-fi hip-hop when coding")  # near
    assert mem.fact_count() == 2
    hits = mem.search("what music to play?", k=1)
    assert hits and "lo-fi" in hits[0]
    assert mem.search("quantum chromodynamics", k=3, min_sim=0.75) == []


def test_memory_forget(mem):
    mem.add_fact("User's favorite color is teal")
    gone = mem.forget("favorite color")
    assert gone and "teal" in gone
    assert mem.fact_count() == 0
    assert mem.forget("anything at all") is None


def test_memory_replace_archives(mem):
    mem.add_fact("Fact one about coding habits")
    mem.add_fact("Fact two about travel plans")
    mem.replace_facts(["Merged fact about coding and travel"])
    assert mem.fact_count() == 1
    archived = mem.db.execute("SELECT COUNT(*) FROM facts_archive").fetchone()[0]
    assert archived == 2


def test_memory_kv(mem):
    assert mem.get_kv("persona") is None
    mem.set_kv("persona", "v1")
    mem.set_kv("persona", "v2")
    assert mem.get_kv("persona") == "v2"


def test_parse_facts():
    assert _parse_facts('noise ["a", "b"] trailing') == ["a", "b"]
    assert _parse_facts("no json") == []
    assert _parse_facts("[]") == []
    assert _parse_facts('[1, "ok", null]') == ["ok"]


# ── health tools against an isolated memory ─────────────────────────────
@pytest.fixture()
def isolated_memory(tmp_path, monkeypatch):
    import ollama

    import jarvis.memory as memmod

    m = Memory(tmp_path / "h.db", ollama.Client(host=CFG.host), CFG.embed_model)
    monkeypatch.setattr(memmod, "_instance", m)
    return m


def test_health_logging_roundtrip(isolated_memory):
    from jarvis.tools.health import get_diet_log, get_training_log, log_checkin, log_meal, log_workout

    assert "No meals" in get_diet_log()
    log_meal("2 eggs and toast", 420, 24, 30, 26)
    out = get_diet_log()
    assert "2 eggs and toast" in out and "420" in out and "Totals" in out
    log_checkin(8, 7.5, "shoulders")
    log_workout("push day", True)
    tlog = get_training_log()
    assert "push day" in tlog and "energy 8/10" in tlog


def test_digest_seen_dedup(isolated_memory):
    from jarvis.digest import _mark_seen, _unseen

    items = [{"link": "https://a"}, {"link": "https://b"}]
    assert len(_unseen(items, isolated_memory)) == 2
    _mark_seen(items[:1], isolated_memory)
    assert [i["link"] for i in _unseen(items, isolated_memory)] == ["https://b"]
