"""macOS system control: volume, brightness, appearance, power, screenshots,
Wi-Fi, and the user's own Shortcuts — everything a voice command like
"turn it down" or "dark mode" needs.

Session-ending actions (sleep) sit behind confirmation; cheap reversible
toggles stay ungated so voice use is fluid. Some tools trigger one-time
macOS permission prompts (System Events automation, screen recording).
"""

import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from . import tool


def _run(cmd: list[str], timeout: int = 15) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"{cmd[0]} failed")
    return proc.stdout.strip()


def _osascript(script: str) -> str:
    return _run(["osascript", "-e", script])


@tool
def set_volume(level: int) -> str:
    """Set system output volume, 0-100."""
    level = max(0, min(100, level))
    _osascript(f"set volume output volume {level}")
    return f"Volume set to {level}%."


@tool
def mute(on: bool = True) -> str:
    """Mute (true) or unmute (false) system audio."""
    _osascript(f"set volume {'with' if on else 'without'} output muted")
    return "Muted." if on else "Unmuted."


@tool
def set_brightness(level: float) -> str:
    """Set display brightness from 0.0 (dim) to 1.0 (max)."""
    path = shutil.which("brightness") or "/opt/homebrew/bin/brightness"
    if not Path(path).exists():
        return "The brightness helper isn't installed — run: brew install brightness"
    _run([path, str(max(0.0, min(1.0, level)))])
    return f"Brightness set to {int(level * 100)}%."


@tool
def toggle_dark_mode() -> str:
    """Switch macOS between light and dark appearance."""
    _osascript(
        'tell application "System Events" to tell appearance preferences to '
        "set dark mode to not dark mode"
    )
    mode = _osascript(
        'tell application "System Events" to tell appearance preferences to get dark mode'
    )
    return f"Switched to {'dark' if mode == 'true' else 'light'} mode."


@tool
def take_screenshot() -> str:
    """Capture the whole screen to a PNG on the Desktop; returns the path."""
    path = Path.home() / "Desktop" / f"screenshot-{datetime.now():%Y%m%d-%H%M%S}.png"
    try:
        _run(["screencapture", "-x", str(path)])
    except RuntimeError as e:
        if "could not create image" in str(e):
            return (
                "Screenshot blocked: grant Screen Recording permission to the "
                "terminal in System Settings → Privacy & Security, then retry."
            )
        raise
    return f"Screenshot saved to {path}."


@tool
def get_system_status() -> str:
    """Battery level and charging state, free disk space, current volume,
    and Wi-Fi network."""
    m = re.search(r"(\d+)%;\s*([\w ]+?);", _run(["pmset", "-g", "batt"]) + ";")
    battery = f"{m.group(1)}% ({m.group(2).strip()})" if m else "unknown"
    du = shutil.disk_usage("/")
    vol = _osascript("output volume of (get volume settings)")
    try:
        wifi = _run(["networksetup", "-getairportnetwork", _wifi_device()])
        wifi = "not connected" if "not associated" in wifi else wifi.split(": ", 1)[-1]
    except Exception:
        wifi = "unknown"
    return (
        f"Battery: {battery} · Disk free: {du.free / 1e9:.0f} of {du.total / 1e9:.0f} GB · "
        f"Volume: {vol}% · Wi-Fi: {wifi}"
    )


def _wifi_device() -> str:
    out = _run(["networksetup", "-listallhardwareports"])
    m = re.search(r"Wi-Fi\nDevice: (\w+)", out)
    return m.group(1) if m else "en0"


@tool
def wifi_power(on: bool) -> str:
    """Turn Wi-Fi on or off."""
    _run(["networksetup", "-setairportpower", _wifi_device(), "on" if on else "off"])
    return f"Wi-Fi turned {'on' if on else 'off'}."


@tool
def lock_screen() -> str:
    """Turn the display off, locking the Mac."""
    _run(["pmset", "displaysleepnow"])
    return "Display off — Mac locked."


@tool(requires_confirmation=True)
def sleep_mac() -> str:
    """Put the whole Mac to sleep."""
    _run(["pmset", "sleepnow"])
    return "Going to sleep."


@tool
def list_shortcuts() -> str:
    """List the user's macOS Shortcuts by name."""
    out = _run(["shortcuts", "list"], timeout=30)
    return out or "No shortcuts found."


@tool
def run_shortcut(name: str) -> str:
    """Run one of the user's macOS Shortcuts by exact name — their own
    automations for Focus modes, HomeKit, and anything else."""
    _run(["shortcuts", "run", name], timeout=60)
    return f"Ran shortcut '{name}'."
