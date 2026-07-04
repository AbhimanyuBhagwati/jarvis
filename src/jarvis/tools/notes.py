"""Markdown notes in a local folder (Obsidian-compatible plain files)."""

from __future__ import annotations

import re
import subprocess
from datetime import datetime
from pathlib import Path

from . import tool
from ..config import Config


def _notes_dir() -> Path:
    d = Path(Config.load().notes_dir).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _slug(title: str) -> str:
    return re.sub(r"[^\w\s-]", "", title).strip().lower().replace(" ", "-") or "note"


def _find(title: str) -> Path | None:
    d = _notes_dir()
    exact = d / f"{_slug(title)}.md"
    if exact.exists():
        return exact
    matches = [p for p in d.glob("*.md") if _slug(title) in p.stem]
    return matches[0] if matches else None


@tool
def write_note(title: str, content: str) -> str:
    """Save a markdown note. If a note with this title exists, the content is
    appended to it with a timestamp; otherwise a new note is created."""
    path = _find(title) or _notes_dir() / f"{_slug(title)}.md"
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    if path.exists():
        path.write_text(path.read_text() + f"\n\n---\n*{stamp}*\n\n{content}\n")
        return f"Appended to note '{path.stem}'."
    path.write_text(f"# {title}\n*{stamp}*\n\n{content}\n")
    return f"Created note '{path.stem}'."


@tool
def read_note(title: str) -> str:
    """Read a note by its title (fuzzy match on the name). If you are not
    sure of the title, call list_notes first instead of guessing names."""
    path = _find(title)
    if path is None:
        return f"No note matching '{title}'. Use list_notes to see what exists."
    return path.read_text()


@tool
def open_note(title: str) -> str:
    """Open a note file in the user's default editor. Use when they ask to
    open or see the file itself, rather than have you read its contents."""
    path = _find(title)
    if path is None:
        return f"No note matching '{title}'. Use list_notes to see what exists."
    subprocess.run(["open", str(path)], check=True)
    return f"Opened '{path.stem}' in the default editor."


@tool
def list_notes() -> str:
    """List all of the user's notes with their last-modified dates."""
    notes = sorted(_notes_dir().glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not notes:
        return "No notes yet."
    return "\n".join(
        f"- {p.stem} (modified {datetime.fromtimestamp(p.stat().st_mtime):%b %d %Y})"
        for p in notes
    )


@tool
def search_notes(query: str) -> str:
    """Search all notes for a word or phrase; returns matching lines with
    the note they came from."""
    hits = []
    for p in _notes_dir().glob("*.md"):
        for line in p.read_text().splitlines():
            if query.lower() in line.lower():
                hits.append(f"[{p.stem}] {line.strip()}")
    if not hits:
        return f"No notes mention '{query}'."
    return "\n".join(hits[:20])
