"""Basic system tools."""

import subprocess
from datetime import datetime

from . import tool


@tool
def current_datetime() -> str:
    """Get the current local date, time, and weekday."""
    return datetime.now().strftime("%A, %B %d, %Y, %I:%M %p")


def _osascript(script: str) -> None:
    proc = subprocess.run(
        ["osascript", "-e", script], capture_output=True, text=True, timeout=10
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "AppleScript failed")


@tool
def open_app(name: str) -> str:
    """Open (or bring to front) a macOS application by name, e.g. 'Google
    Chrome', 'Notes', 'Visual Studio Code'."""
    _osascript(f'tell application "{name}" to activate')
    return f"Opened {name}."


@tool(requires_confirmation=True)
def quit_app(name: str) -> str:
    """Quit a macOS application by name (e.g. close the browser)."""
    _osascript(f'tell application "{name}" to quit')
    return f"Quit {name}."
