"""Morning digest: fresh arXiv papers and news, scored against the user's
interests, composed by the model into a dated note.

Interest scoring blends the config's seed topics with everything memory
knows about the user — the digest gets more personal as memory grows.
"""

from __future__ import annotations

import time
from array import array
from datetime import datetime
from typing import Any

import feedparser

from .config import Config
from .llm import LLM
from .memory import Memory, get_memory

ARXIV_API = (
    "https://export.arxiv.org/api/query?search_query={query}"
    "&sortBy=submittedDate&sortOrder=descending&max_results=30"
)

COMPOSE_PROMPT = """\
You write {name}'s morning digest for {user} from the candidate items below.

Rules:
- Use ONLY the provided items. Never invent items, titles, links, or details.
- Pick the items genuinely worth {user}'s time; silently drop the rest.
- Group into "## Papers" and "## News" (omit a group with nothing in it).
- Each item: a markdown link using the given URL, then one sentence on why
  it matters to {user}.
- Start with a one-line overview of the day. Keep the whole digest tight.
"""


def _fetch_arxiv(categories: list[str]) -> list[dict[str, Any]]:
    if not categories:
        return []
    query = "+OR+".join(f"cat:{c}" for c in categories)
    feed = feedparser.parse(ARXIV_API.format(query=query))
    return [
        {
            "source": "arXiv",
            "title": " ".join(e.title.split()),
            "summary": " ".join(getattr(e, "summary", "").split()),
            "link": e.link,
        }
        for e in feed.entries
    ]


def _fetch_rss(feeds: list[str]) -> list[dict[str, Any]]:
    items = []
    for url in feeds:
        feed = feedparser.parse(url)
        source = feed.feed.get("title", url)
        for e in feed.entries[:15]:
            items.append(
                {
                    "source": source,
                    "title": " ".join(getattr(e, "title", "").split()),
                    "summary": " ".join(getattr(e, "summary", "").split()),
                    "link": getattr(e, "link", ""),
                }
            )
    return items


def _unseen(items: list[dict], memory: Memory) -> list[dict]:
    memory.db.execute(
        "CREATE TABLE IF NOT EXISTS digest_seen (link TEXT PRIMARY KEY, ts REAL)"
    )
    seen = {link for (link,) in memory.db.execute("SELECT link FROM digest_seen")}
    return [i for i in items if i["link"] and i["link"] not in seen]


def _mark_seen(items: list[dict], memory: Memory) -> None:
    memory.db.executemany(
        "INSERT OR IGNORE INTO digest_seen (link, ts) VALUES (?, ?)",
        [(i["link"], time.time()) for i in items],
    )
    memory.db.commit()


def _rank(items: list[dict], config: Config, memory: Memory, k: int = 12) -> list[dict]:
    interest_vecs = memory.embed_many(config.interests) if config.interests else []
    interest_vecs += [
        array("f", bytes(blob))
        for (blob,) in memory.db.execute("SELECT embedding FROM facts")
    ]
    if not interest_vecs or not items:
        return items[:k]
    item_vecs = memory.embed_many(
        [f"{i['title']}. {i['summary']}"[:800] for i in items]
    )
    for item, vec in zip(items, item_vecs):
        item["score"] = max(memory.cosine(vec, iv) for iv in interest_vecs)
    ranked = sorted(items, key=lambda i: i["score"], reverse=True)
    good = [i for i in ranked if i["score"] >= 0.4]
    return (good or ranked[:5])[:k]


def run_digest(config: Config, llm: LLM, on_text) -> str:
    """Build today's digest, stream it via on_text, save it as a note.
    Returns the note title."""
    memory = get_memory()
    items = _fetch_arxiv(config.arxiv_categories) + _fetch_rss(config.rss_feeds)
    items = _unseen(items, memory)
    if not items:
        return ""
    top = _rank(items, config, memory)
    listing = "\n\n".join(
        f"[{i['source']}] {i['title']}\nURL: {i['link']}\n{i['summary'][:300]}"
        for i in top
    )
    result = llm.stream_turn(
        [
            {
                "role": "system",
                "content": COMPOSE_PROMPT.format(name=config.name, user=config.user),
            },
            {"role": "user", "content": listing},
        ],
        [],
        on_text,
    )
    _mark_seen(top, memory)
    from .tools.notes import write_note

    title = f"Digest {datetime.now():%Y-%m-%d}"
    write_note(title, result.content)
    return title
