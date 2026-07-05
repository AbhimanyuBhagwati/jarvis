"""Long-term memory: episodic log + extracted facts with vector recall.

SQLite for storage, nomic-embed-text (via Ollama) for embeddings, and
brute-force cosine similarity for search — plenty fast at personal scale
(thousands of facts). Swap in sqlite-vec if it ever gets slow.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from array import array
from math import sqrt
from pathlib import Path

import ollama

from .config import Config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    ts REAL NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    fact TEXT NOT NULL UNIQUE,
    embedding BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS facts_archive (
    ts REAL NOT NULL,
    fact TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    value TEXT NOT NULL
);
"""

EXTRACTION_PROMPT = """\
You extract durable facts about the user from a conversation transcript.

Return a JSON array of short, standalone statements about the user:
preferences, interests, ongoing projects, plans, habits, relationships, and
biographical details that will still matter weeks from now.

Rules:
- Only include things the user actually stated about themselves.
- Ignore one-off requests, moods, and what the user wants right now ("play
  music", "I want to focus tonight") — those are tasks, not facts.
- Ignore transient physical or mental state: last night's sleep, today's
  energy, current soreness or mood. Those belong in daily logs, and will be
  false tomorrow.
- Do not generalize: a single request is not a preference or personality trait.
- Nothing about the assistant, the current date/time, or task mechanics.
- Each fact must make sense on its own, out of context.
- Prefer few, high-confidence facts. Most sessions contain ZERO durable facts,
  and returning [] is the normal, expected answer.

Respond with ONLY the JSON array, no other text.
"""


class Memory:
    def __init__(self, db_path: Path, client: ollama.Client, embed_model: str):
        self.client = client
        self.embed_model = embed_model
        db_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: web-UI turns run in worker threads; the
        # bundled SQLite is serialized, so sharing one connection is safe.
        self.db = sqlite3.connect(db_path, check_same_thread=False)
        self.db.executescript(_SCHEMA)
        self.session_id = uuid.uuid4().hex[:12]

    def embed(self, text: str) -> array:
        vec = self.client.embed(model=self.embed_model, input=text).embeddings[0]
        return array("f", vec)

    def embed_many(self, texts: list[str]) -> list[array]:
        resp = self.client.embed(model=self.embed_model, input=texts)
        return [array("f", v) for v in resp.embeddings]

    @staticmethod
    def cosine(a: array, b: array) -> float:
        dot = na = nb = 0.0
        for x, y in zip(a, b):
            dot += x * y
            na += x * x
            nb += y * y
        return dot / (sqrt(na) * sqrt(nb) or 1.0)

    def log(self, role: str, content: str) -> None:
        self.db.execute(
            "INSERT INTO messages (session_id, ts, role, content) VALUES (?, ?, ?, ?)",
            (self.session_id, time.time(), role, content),
        )
        self.db.commit()

    def add_fact(self, fact: str) -> bool:
        """Store a fact unless a near-duplicate already exists."""
        fact = " ".join(fact.split())
        if not fact:
            return False
        emb = self.embed(fact)
        for _fact, blob in self.db.execute("SELECT fact, embedding FROM facts"):
            if self.cosine(emb, array("f", bytes(blob))) > 0.85:
                return False
        try:
            self.db.execute(
                "INSERT INTO facts (ts, fact, embedding) VALUES (?, ?, ?)",
                (time.time(), fact, emb.tobytes()),
            )
            self.db.commit()
        except sqlite3.IntegrityError:
            return False
        return True

    def search(self, query: str, k: int = 3, min_sim: float = 0.45) -> list[str]:
        rows = self.db.execute("SELECT fact, embedding FROM facts").fetchall()
        if not rows:
            return []
        q = self.embed(query)
        scored = sorted(
            ((self.cosine(q, array("f", bytes(blob))), fact) for fact, blob in rows),
            reverse=True,
        )
        return [fact for sim, fact in scored[:k] if sim >= min_sim]

    def fact_count(self) -> int:
        return self.db.execute("SELECT COUNT(*) FROM facts").fetchone()[0]

    def all_facts(self) -> list[str]:
        return [f for (f,) in self.db.execute("SELECT fact FROM facts ORDER BY id")]

    def replace_facts(self, new_facts: list[str]) -> None:
        """Swap in a consolidated fact list; the old set goes to the archive."""
        now = time.time()
        self.db.execute(
            "INSERT INTO facts_archive (ts, fact) SELECT ?, fact FROM facts", (now,)
        )
        self.db.execute("DELETE FROM facts")
        embeddings = self.embed_many(new_facts)
        self.db.executemany(
            "INSERT OR IGNORE INTO facts (ts, fact, embedding) VALUES (?, ?, ?)",
            [(now, f, e.tobytes()) for f, e in zip(new_facts, embeddings)],
        )
        self.db.commit()

    def get_kv(self, key: str) -> str | None:
        row = self.db.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_kv(self, key: str, value: str) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO kv (key, ts, value) VALUES (?, ?, ?)",
            (key, time.time(), value),
        )
        self.db.commit()

    def forget(self, query: str) -> str | None:
        """Delete the stored fact closest to the query. Returns it, or None."""
        rows = self.db.execute("SELECT id, fact, embedding FROM facts").fetchall()
        if not rows:
            return None
        q = self.embed(query)
        sim, fact_id, fact = max(
            (self.cosine(q, array("f", bytes(blob))), fid, f) for fid, f, blob in rows
        )
        if sim < 0.5:
            return None
        self.db.execute("DELETE FROM facts WHERE id = ?", (fact_id,))
        self.db.commit()
        return fact

    def extract_and_store(self, llm) -> int:
        """Distill this session's transcript into durable facts. Returns how
        many new facts were learned."""
        # Only the user's own words: extracting from assistant replies lets the
        # model's fabrications get laundered into stored "facts".
        rows = self.db.execute(
            "SELECT content FROM messages WHERE session_id = ? AND role = 'user' ORDER BY id",
            (self.session_id,),
        ).fetchall()
        transcript = "\n".join(f"user: {content}" for (content,) in rows if content)
        # A few words of chit-chat never contain durable facts; skip the
        # model call so quitting stays instant.
        if len(transcript.strip()) < 40:
            return 0
        result = llm.stream_turn(
            [
                {"role": "system", "content": EXTRACTION_PROMPT},
                {"role": "user", "content": transcript},
            ],
            [],
            lambda _: None,
        )
        return sum(self.add_fact(f) for f in _parse_facts(result.content))


def _parse_facts(text: str) -> list[str]:
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        items = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [i for i in items if isinstance(i, str) and 0 < len(i) < 300]


_instance: Memory | None = None


def get_memory() -> Memory:
    global _instance
    if _instance is None:
        cfg = Config.load()
        _instance = Memory(
            Path(cfg.data_dir).expanduser() / "memory.db",
            ollama.Client(host=cfg.host),
            cfg.embed_model,
        )
    return _instance
