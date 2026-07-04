"""Install the launchd job that delivers the morning digest.

launchd (not cron) is the right macOS primitive: calendar jobs missed while
the laptop sleeps run on wake instead of being skipped.
"""

from __future__ import annotations

import plistlib
import shutil
import subprocess
from pathlib import Path

from .config import Config

def _install_job(action: str, hour: int, config: Config, weekday: int | None = None) -> str:
    label = f"com.jarvis.{action}"
    plist = Path(f"~/Library/LaunchAgents/{label}.plist").expanduser()
    uv = shutil.which("uv") or str(Path("~/.local/bin/uv").expanduser())
    project = Path(__file__).resolve().parents[2]
    log = Path(config.data_dir).expanduser() / f"{action}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    calendar: dict = {"Hour": hour, "Minute": 0}
    if weekday is not None:
        calendar["Weekday"] = weekday
    spec = {
        "Label": label,
        "ProgramArguments": [uv, "run", "--project", str(project), "jarvis", action],
        "StartCalendarInterval": calendar,
        "StandardOutPath": str(log),
        "StandardErrorPath": str(log),
    }
    plist.parent.mkdir(parents=True, exist_ok=True)
    plist.write_bytes(plistlib.dumps(spec))
    subprocess.run(["launchctl", "unload", str(plist)], capture_output=True)
    result = subprocess.run(
        ["launchctl", "load", str(plist)], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"launchctl load failed for {label}: {result.stderr.strip()}")
    days = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    when = f"{days[weekday]} " if weekday is not None else "daily "
    return f"{action} {when}at {hour:02d}:00 → log {log} (remove: launchctl unload {plist} && rm {plist})"


def install(config: Config) -> str:
    return "\n".join(
        [
            _install_job("digest", config.digest_hour, config),
            _install_job("reflect", config.reflect_hour, config),
            _install_job("suggest", config.suggest_hour, config, config.suggest_weekday),
        ]
    )
