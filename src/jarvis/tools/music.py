"""Control Apple Music via AppleScript.

macOS will show a one-time automation permission prompt the first time any
of these run.
"""

import subprocess

from . import tool


def _run(script: str) -> str:
    proc = subprocess.run(
        ["osascript", "-e", script], capture_output=True, text=True, timeout=15
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "AppleScript failed")
    return proc.stdout.strip()


@tool
def play_music(query: str = "") -> str:
    """Play music in Apple Music. Pass a song, artist, or album name to search
    the user's library; pass nothing to resume whatever was playing."""
    if not query:
        _run('tell application "Music" to play')
        return "Resumed playback."
    q = query.replace('"', '\\"')
    found = _run(
        f'''
        tell application "Music"
            set hits to (every track whose name contains "{q}" or artist contains "{q}" or album contains "{q}")
            if (count of hits) is 0 then return ""
            play item 1 of hits
            return name of item 1 of hits & " — " & artist of item 1 of hits
        end tell'''
    )
    if found:
        return f"Playing {found}"
    return (
        f"No match for '{query}' in the user's Apple Music library. "
        "Nothing was played — tell the user and ask what they'd like instead."
    )


@tool
def pause_music() -> str:
    """Pause Apple Music playback."""
    _run('tell application "Music" to pause')
    return "Paused."


@tool
def now_playing() -> str:
    """Get the song currently playing in Apple Music."""
    out = _run(
        '''
        tell application "Music"
            if player state is playing then
                return name of current track & " — " & artist of current track
            else
                return "nothing"
            end if
        end tell'''
    )
    return f"Now playing: {out}" if out != "nothing" else "Nothing is playing."
