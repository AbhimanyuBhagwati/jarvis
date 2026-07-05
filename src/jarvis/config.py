"""Configuration loaded from config.toml in the project root, with defaults."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    model: str = "qwen3:30b"
    host: str = "http://localhost:11434"
    name: str = "Jarvis"
    user: str = "there"
    think: bool | None = None
    num_ctx: int = 32768
    temperature: float = 0.3
    max_steps: int = 8
    notes_dir: str = "~/Documents/JarvisNotes"
    data_dir: str = "~/.jarvis"
    embed_model: str = "nomic-embed-text"
    mcp_servers: dict[str, dict] = field(default_factory=dict)
    agents: dict[str, dict] = field(default_factory=dict)
    vision_model: str = "gemma4"
    interests: list[str] = field(default_factory=list)
    arxiv_categories: list[str] = field(default_factory=lambda: ["cs.AI"])
    rss_feeds: list[str] = field(
        default_factory=lambda: ["https://news.ycombinator.com/rss"]
    )
    digest_hour: int = 8
    reflect_hour: int = 3
    stt_model: str = "mlx-community/whisper-large-v3-turbo"
    tts_voice: str = "bm_george"
    tts_speed: float = 1.0
    music: str = "ytmusic"
    follow_up_seconds: float = 8.0
    barge_in: bool = True
    keep_alive: str = "-1"
    ui_port: int = 8765
    city: str = ""
    suggest_weekday: int = 5
    suggest_hour: int = 17

    @classmethod
    def load(cls) -> Config:
        path = ROOT / "config.toml"
        if not path.exists():
            return cls()
        data = tomllib.loads(path.read_text())
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})
