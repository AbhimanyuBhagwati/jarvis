"""YouTube Music: search via ytmusicapi (no login needed for search),
playback in the default browser, transport via nowplaying-cli when present.

Note: nowplaying-cli relies on Apple's private MediaRemote API, which Apple
has broken in some macOS releases — the tools degrade to honest "use the
media keys" messages when it's unavailable.
"""

import shutil
import subprocess

from . import tool

_client = None


def _yt():
    global _client
    if _client is None:
        from ytmusicapi import YTMusic

        _client = YTMusic()
    return _client


def _npcli(*args: str) -> str | None:
    """Run nowplaying-cli; None means it's unavailable or broken."""
    path = shutil.which("nowplaying-cli") or "/opt/homebrew/bin/nowplaying-cli"
    try:
        proc = subprocess.run([path, *args], capture_output=True, text=True, timeout=5)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip()


@tool
def play_music(query: str = "") -> str:
    """Play a song, artist, album, or playlist on YouTube Music (opens in the
    browser). Pass nothing to resume paused playback."""
    if not query:
        if _npcli("play") is None:
            return "Can't resume remotely — ask the user to press the play media key."
        return "Resumed playback."
    hits = _yt().search(query, filter="songs", limit=5)
    if not hits:
        return f"No YouTube Music match for '{query}'. Nothing was played."
    top = hits[0]
    artists = ", ".join(a["name"] for a in top.get("artists", []) if a.get("name"))
    subprocess.run(
        ["open", f"https://music.youtube.com/watch?v={top['videoId']}"], check=True
    )
    return f"Playing {top['title']} — {artists} on YouTube Music."


@tool
def pause_music() -> str:
    """Pause whatever is currently playing."""
    if _npcli("pause") is None:
        return "Can't pause remotely — ask the user to press the pause media key."
    return "Paused."


@tool
def now_playing() -> str:
    """Get the currently playing track."""
    title = _npcli("get", "title")
    artist = _npcli("get", "artist")
    if not title or title == "null":
        return "Nothing seems to be playing (or media info is unavailable)."
    return f"Now playing: {title}" + (f" — {artist}" if artist and artist != "null" else "")
